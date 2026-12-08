"""Run against the same HF custom class as the configured Nanbeige checkpoint."""

import os

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from loopquant.lctc import _run_trajectory
from loopquant.low_rank.adapter import run_block
from loopquant.models import configure_looped_model
from loopquant.quantization import QUANTIZATION_CONTEXT, rotate_ouro_backbone


def test_nanbeige_native_trajectory_and_rotation():
    source = os.environ.get("NANBEIGE_MODEL_PATH")
    if not source:
        pytest.skip("set NANBEIGE_MODEL_PATH to the Nanbeige4.2-3B HF directory")
    cfg = AutoConfig.from_pretrained(source, trust_remote_code=True, local_files_only=True)
    cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size = 128, 256, 96
    cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim = 2, 4, 2, 32
    cfg.bos_token_id, cfg.eos_token_id, cfg.pad_token_id = 1, 2, 0
    torch.manual_seed(17)
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, attn_implementation="sdpa").eval()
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
