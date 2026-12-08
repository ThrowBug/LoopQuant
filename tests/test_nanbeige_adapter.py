"""Run against the same HF custom class as the configured Nanbeige checkpoint."""

import os
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from loopquant.checkpoint import load_quantized_checkpoint, save_quantized_checkpoint
from loopquant.config import LoopQuantConfig
from loopquant.lctc import _run_trajectory
from loopquant.low_rank.adapter import run_block
from loopquant.low_rank.pipeline import LowRankPipeline
from loopquant.models import configure_looped_model
from loopquant.pipeline import LoopQuantPipeline
from loopquant.quantization import QUANTIZATION_CONTEXT, rotate_ouro_backbone


@pytest.fixture
def native_model():
    source = os.environ.get("NANBEIGE_MODEL_PATH")
    if not source:
        pytest.skip("set NANBEIGE_MODEL_PATH to the Nanbeige4.2-3B HF directory")
    cfg = AutoConfig.from_pretrained(source, trust_remote_code=True, local_files_only=True)
    cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size = 128, 256, 96
    cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim = 2, 4, 2, 32
    cfg.bos_token_id, cfg.eos_token_id, cfg.pad_token_id = 1, 2, 0
    torch.manual_seed(17)
    model = AutoModelForCausalLM.from_config(
        cfg, trust_remote_code=True, attn_implementation="sdpa", torch_dtype=torch.float32).eval()
    return model


def test_nanbeige_native_trajectory_and_rotation(native_model):
    model = native_model
    configure_looped_model(model, 2)
    tokens = torch.tensor([[3, 5, 7, 9], [9, 7, 5, 3]])
    observed = []
    block = model.model.layers[0]
    handle = block.register_forward_hook(lambda _, args, kwargs, out: observed.append(
        (kwargs["loop_idx"], QUANTIZATION_CONTEXT.current_loop, args[0], out[0])), with_kwargs=True)
    try:
        with torch.no_grad():
            reference = model(tokens, use_cache=False).logits
    finally:
        handle.remove()
    assert [(loop, selected) for loop, selected, _, _ in observed] == [(0, 0), (1, 1)]
    with torch.no_grad():
        for loop, _, hidden, expected in observed:
            torch.testing.assert_close(run_block(model, block, hidden, loop), expected)
        _, states, _ = _run_trajectory(model, tokens)
        torch.testing.assert_close(model.lm_head(states[-1]), reference)
        rotate_ouro_backbone(model)
        torch.testing.assert_close(model(tokens, use_cache=False).logits, reference, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("algorithm", ["loopquant", "low_rank"])
def test_nanbeige_quantize_and_reload(native_model, tmp_path, algorithm):
    model = native_model
    teacher = deepcopy(model)
    configure_looped_model(model, 2, quantization_hooks=algorithm == "loopquant")
    configure_looped_model(teacher, 2)
    tokens = torch.tensor([[3, 5, 7, 9], [9, 7, 5, 3]])
    tokenizer = AutoTokenizer.from_pretrained(os.environ["NANBEIGE_MODEL_PATH"], local_files_only=True)
    suffix = "_low_rank_rotation" if algorithm == "low_rank" else ""
    config = LoopQuantConfig.from_yaml(Path(__file__).resolve().parents[1] / "configs" /
                                       f"nanbeige_3b_w4a4{suffix}.yaml")
    config.calibration.update(cache_dir=str(tmp_path / "cache"), num_samples=2, sequence_length=4, batch_size=1)
    if algorithm == "low_rank":
        config.method["solver"]["iterations"] = 1
        LowRankPipeline(config, device="cpu").run(model, tokenizer, tokens)
    else:
        config.method["cldc"]["optimization_steps"] = 1
        config.method["lctc"]["updates"] = 1
        QUANTIZATION_CONTEXT.configure(2)
        QUANTIZATION_CONTEXT.enabled = False
        LoopQuantPipeline(config, device="cpu").run(model, tokenizer, tokens, teacher_model=teacher)
    snapshot = tmp_path / "checkpoint"
    with torch.no_grad():
        expected = model(tokens).logits
    save_quantized_checkpoint(model, tokenizer, snapshot, quantization_config=config.to_dict())
    restored, _ = load_quantized_checkpoint(snapshot, device="cpu", num_loops=2)
    with torch.no_grad():
        torch.testing.assert_close(restored(tokens).logits, expected, rtol=0, atol=0)
