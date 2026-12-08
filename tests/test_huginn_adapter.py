import os
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from loopquant.checkpoint import load_quantized_checkpoint, save_quantized_checkpoint
from loopquant.config import LoopQuantConfig
from loopquant.grouping import activation_group_count
from loopquant.lctc import _fake_quantize_with_group_clip
from loopquant.low_rank.pipeline import LowRankPipeline
from loopquant.low_rank.quantization import quantize_activation
from loopquant.models import configure_looped_model
from loopquant.pipeline import LoopQuantPipeline
from loopquant.quantization import QUANTIZATION_CONTEXT, fake_quantize_groupwise, rotate_ouro_backbone


def test_tail_group_uses_its_own_scale():
    x = torch.linspace(-3, 5, 5280)[None, :]
    padded = torch.nn.functional.pad(x, (0, 96))
    assert activation_group_count(5280, 128) == 42
    for function in (fake_quantize_groupwise, quantize_activation):
        torch.testing.assert_close(function(x, 4, 128), function(padded, 4, 128)[:, :5280])
    clip = torch.linspace(0.7, 1, 42)
    torch.testing.assert_close(_fake_quantize_with_group_clip(x, 4, clip, 128),
                               _fake_quantize_with_group_clip(padded, 4, clip, 128)[:, :5280])


@pytest.fixture
def native():
    source = os.environ.get("HUGINN_MODEL_PATH")
    if not source:
        pytest.skip("set HUGINN_MODEL_PATH to the huginn-0125 HF directory")
    reference = AutoConfig.from_pretrained(source, trust_remote_code=True, local_files_only=True)
    cfg = type(reference)(n_embd=160, n_heads=5, n_layers=3, n_layers_in_prelude=1,
                          n_layers_in_recurrent_block=1, n_layers_in_coda=1, intermediate_size=256,
                          block_size=32, vocab_size=128, mean_recurrence=6, mean_backprop_depth=1)
    cfg.auto_map, cfg._name_or_path = reference.auto_map, str(Path(source).resolve())
    torch.manual_seed(41)
    return AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, torch_dtype=torch.float32).eval()


def test_six_step_native_equivalence(native):
    tokens = torch.tensor([[3, 4, 5, 6]])
    with torch.no_grad():
        torch.manual_seed(12)
        expected = native(tokens, num_steps=6).logits
        configure_looped_model(native, 6)
        steps = []
        hook = native.transformer.core_block[0].register_forward_hook(
            lambda *_: steps.append(QUANTIZATION_CONTEXT.current_loop))
        torch.manual_seed(12)
        torch.testing.assert_close(native(tokens).logits, expected, atol=1e-5, rtol=1e-4)
        hook.remove()
        assert steps == list(range(6))
        rotate_ouro_backbone(native)
        torch.manual_seed(12)
        torch.testing.assert_close(native(tokens).logits, expected, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("algorithm,device", [
    ("loopquant", "cpu"), ("low_rank", "cpu"),
    pytest.param("low_rank", "cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_raven_both_quantizers_and_reload(native, tmp_path, algorithm, device):
    native = native.to(device)
    teacher = deepcopy(native)
    configure_looped_model(native, 6, quantization_hooks=algorithm == "loopquant")
    configure_looped_model(teacher, 6)
    tokens = torch.tensor([[3, 4, 5, 6], [6, 5, 4, 3]])
    tokenizer = AutoTokenizer.from_pretrained(os.environ["HUGINN_MODEL_PATH"], local_files_only=True)
    suffix = "_low_rank_rotation" if algorithm == "low_rank" else ""
    config = LoopQuantConfig.from_yaml(Path(__file__).resolve().parents[1] / "configs" /
                                       f"huginn_6step_w4a4{suffix}.yaml")
    config.calibration.update(cache_dir=str(tmp_path / "cache"), num_samples=2, sequence_length=4, batch_size=1)
    if algorithm == "low_rank":
        config.method["solver"]["iterations"] = 1
        result = LowRankPipeline(config, device=device).run(native, tokenizer, tokens)
        records = result.stage_summaries["low_rank_solver"]["linears"]
        assert [(r["block"], len(r["rank_schedule"])) for r in records] == (
            [(0, 1)] * 7 + [(1, 6)] + [(2, 6)] * 7 + [(3, 1)] * 7)
    else:
        config.method["cldc"]["optimization_steps"] = 1
        config.method["lctc"]["updates"] = 1
        QUANTIZATION_CONTEXT.configure(6)
        QUANTIZATION_CONTEXT.enabled = False
        LoopQuantPipeline(config, device="cpu").run(native, tokenizer, tokens, teacher_model=teacher)
    snapshot = tmp_path / "checkpoint"
    with torch.no_grad():
        torch.manual_seed(12)
        expected = native(tokens.to(device)).logits
    save_quantized_checkpoint(native, tokenizer, snapshot, quantization_config=config.to_dict())
    restored, _ = load_quantized_checkpoint(snapshot, device=device, num_loops=6)
    with torch.no_grad():
        torch.manual_seed(12)
        torch.testing.assert_close(restored(tokens.to(device)).logits, expected, rtol=0, atol=0)
