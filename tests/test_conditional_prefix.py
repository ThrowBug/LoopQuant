"""Token-space oracle for conditional initialization with shared, cumulative prefixes."""

import logging

import pytest
import torch

from loopquant.config import LoopQuantConfig
from loopquant.low_rank import solver
from loopquant.low_rank.quantization import quantize_activation
from loopquant.low_rank.rotation import block_hadamard_transform, rotate_weight


@pytest.mark.parametrize("sharing,branch_input", [("independent", "full_precision"), ("prefix", "quantized")])
def test_conditional_prefix_rejects_incompatible_config(sharing, branch_input):
    with pytest.raises(ValueError, match="conditional_prefix requires"):
        LoopQuantConfig.from_dict({
            "algorithm": "low_rank", "num_loops": 3,
            "method": {"sharing": sharing, "low_rank_input": branch_input,
                       "solver": {"initialization": "conditional_prefix"}},
        })


@pytest.mark.parametrize("rotate", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_first_quantized_step_matches_conditional_token_regression(monkeypatch, caplog, rotate, stream):
    gen = torch.Generator().manual_seed(812)
    loops, count, width, out, rank = 3, 144, 128, 8, 2
    dtype = torch.float64
    x = torch.randn(loops, count, width, generator=gen, dtype=dtype)
    weight = torch.randn(out, width, generator=gen, dtype=dtype)
    y = x @ weight.T + 0.2 * torch.randn(loops, count, out, generator=gen, dtype=dtype)
    z = quantize_activation(block_hadamard_transform(x, 32, 42) if rotate else x, 4, 128)
    reference = rotate_weight(weight, 32, 42) if rotate else weight
    residual = y - z @ reference.T
    probabilities = torch.tensor([0.25, 0.5, 0.25], dtype=dtype)
    damp = 0.003

    def moment(left, right):
        return left.transpose(1, 2) @ right / count

    stats = dict(hessian=moment(z, z), residual_cross=moment(residual, z),
                 low_rank_hessian=moment(x, x), low_rank_cross=moment(residual, x),
                 input_cross=moment(x, z), residual_energy=residual.square().sum((1, 2)) / count)

    # Eliminate the shared columns directly in token space, including their ridge.
    scale = (probabilities / count).sqrt()[:, None, None]
    eye = torch.eye(width, dtype=dtype)
    main = (scale * z).reshape(-1, width)
    ridge = damp * main.square().sum() / width
    main = torch.cat((main, ridge.sqrt() * eye))
    basis = torch.linalg.qr(main).Q
    targets = torch.cat(((scale * residual).reshape(-1, out), torch.zeros(width, out, dtype=dtype)))
    increments = []
    for group in range(loops):
        suffix = scale * x
        suffix[:group] = 0
        branch = torch.cat((suffix.reshape(-1, width), torch.zeros_like(eye)))
        design = branch - basis @ (basis.T @ branch)
        response = targets - basis @ (basis.T @ targets)
        penalty = damp * design.square().sum() / width
        design = torch.cat((design, penalty.sqrt() * eye))
        response = torch.cat((response, torch.zeros(width, out, dtype=dtype)))
        q, upper = torch.linalg.qr(design)
        u, singular, vh = torch.linalg.svd(q.T @ response, full_matrices=False)
        fitted = torch.linalg.solve_triangular(upper, (u[:, :rank] * singular[:rank]) @ vh[:rank], upper=True)
        increments.append(fitted.T)
        targets = targets - branch @ fitted
    expected_main = reference + torch.linalg.lstsq(main, targets).solution.T

    calls = []
    gptq = solver.gptq
    update_prefix = solver._update_prefix

    def check_gptq(candidate, *args, **kwargs):
        if calls:  # The separate fallback uses the first GPTQ call.
            torch.testing.assert_close(candidate, expected_main)
        calls.append("Q")
        return gptq(candidate, *args, **kwargs)

    def check_prefix(candidate, original, a, b, *args, **kwargs):
        calls.append("prefix")
        for left, right, expected in zip(b, a, increments):
            torch.testing.assert_close(left @ right, expected)
        return update_prefix(candidate, original, a, b, *args, **kwargs)

    monkeypatch.setattr(solver, "gptq", check_gptq)
    monkeypatch.setattr(solver, "_update_prefix", check_prefix)
    options = dict(initialization="conditional_prefix", weight_update="regression_gptq", iterations=1,
                   damp_percent=damp, block_size=128, loop_weights=probabilities.tolist(),
                   svd_diagnostics={"enabled": True, "max_calls_per_linear": 1})
    with caplog.at_level(logging.INFO):
        _, _, _, report = solver.solve_linear(
            reference, stats, rank=rank, options=options, group_size=128, sharing="prefix",
            logger=logging.getLogger(__name__), rotation={"enabled": rotate, "block_size": 32, "seed": 42},
            stream_statistics=stream)
    svd_logs = [message for message in caplog.messages if "singular_values=" in message]
    assert len(svd_logs) == 1
    assert "phase=initialization prefix_group=1" in svd_logs[0]
    assert calls == ["Q", "Q", "prefix"]
    prefix = torch.stack(increments).cumsum(0)
    error = y - z @ expected_main.T - x @ prefix.transpose(1, 2)
    per_loop = error.square().sum((1, 2)) / count
    init = report["initialization_report"]
    assert init["performed"]
    torch.testing.assert_close(torch.tensor(init["per_loop_loss"], dtype=dtype), per_loop)
    assert init["continuous_base_loss"] == pytest.approx(float(probabilities @ per_loop))


@pytest.mark.parametrize("rank", [0, 2])
def test_conditional_prefix_checkpoint_roundtrip(tmp_path, rank):
    from loopquant.checkpoint import load_quantized_checkpoint, save_quantized_checkpoint
    from loopquant.low_rank.pipeline import LowRankPipeline
    from loopquant.models import configure_looped_model
    from modeling_tiny_ouro import TinyOuroConfig, TinyOuroForCausalLM
    from test_evaluation import tiny_model_and_tokenizer

    torch.manual_seed(73)
    model = TinyOuroForCausalLM(TinyOuroConfig(hidden_size=128, intermediate_size=128, total_ut_steps=2))
    model = model.to(torch.bfloat16).eval()
    configure_looped_model(model, 2, quantization_hooks=False)
    _, tokenizer = tiny_model_and_tokenizer()
    tokens = torch.tensor([[3, 4, 3], [4, 3, 4]])
    config = LoopQuantConfig.from_dict({
        "algorithm": "low_rank", "num_loops": 2,
        "quantization": {"group_size": 128, "activation_setting": "w4a4"},
        "calibration": {"cache_dir": str(tmp_path / "cache"), "num_samples": 2, "sequence_length": 3},
        "method": {"sharing": "prefix", "rank_step": rank,
                   "rotation": {"enabled": True, "block_size": 32, "seed": 42},
                   "solver": {"initialization": "conditional_prefix", "iterations": 1}},
    })
    result = LowRankPipeline(config, device="cpu").run(model, tokenizer, tokens)
    reports = result.stage_summaries["low_rank_solver"]["linears"]
    assert len(reports) == 7
    for layer in reports:
        assert layer["initialization_report"]["performed"] == bool(rank)
    snapshot = tmp_path / "quantized"
    save_quantized_checkpoint(model, tokenizer, snapshot)
    restored, _ = load_quantized_checkpoint(snapshot, device="cpu", num_loops=2)
    assert restored._low_rank_config["method"]["solver"]["initialization"] == "conditional_prefix"
    with torch.no_grad():
        torch.testing.assert_close(restored(tokens).logits, model(tokens).logits, rtol=0, atol=0)
