"""Six-step Raven execution with separate projection banks for the packed QKV and MLP."""

from functools import wraps

import torch
from torch import nn


class _Packed(nn.Module):
    def __init__(self, packed, names, sizes):
        super().__init__()
        self.names = names
        start = 0
        for name, size in zip(names, sizes, strict=True):
            linear = nn.Linear(packed.in_features, size, bias=packed.bias is not None, device="meta",
                               dtype=packed.weight.dtype)
            linear.weight = nn.Parameter(packed.weight[start:start + size], requires_grad=False)
            if packed.bias is not None:
                linear.bias = nn.Parameter(packed.bias[start:start + size], requires_grad=False)
            self.add_module(name, linear)
            start += size
        if start != packed.out_features:
            raise ValueError("Raven packed projection widths do not sum to the original output width")

    def forward(self, x):
        return torch.cat([getattr(self, name)(x) for name in self.names], dim=-1)


class _Projection(nn.Module):
    def __init__(self, name, linear):
        super().__init__()
        self.name = name
        self.add_module(name, linear)

    def forward(self, x):
        return getattr(self, self.name)(x)


def prepare_projections(model):
    core = model.transformer
    if isinstance(core.adapter, _Projection):
        return
    for block in (*core.prelude, *core.core_block, *core.coda):
        attn, mlp = block.attn, block.mlp
        attn.Wqkv = _Packed(attn.Wqkv, ("q_proj", "k_proj", "v_proj"), attn.chunks)
        attn.proj = _Projection("o_proj", attn.proj)
        half = mlp.fc.out_features // 2
        mlp.fc = _Packed(mlp.fc, ("gate_proj", "up_proj"), (half, half))
        mlp.proj = _Projection("down_proj", mlp.proj)
    core.adapter = _Projection("injection_proj", core.adapter)


def blocks_and_loops(model, loops):
    core = model.transformer
    return [*((block, 1) for block in core.prelude), (core.adapter, loops),
            *((block, loops) for block in core.core_block), *((block, 1) for block in core.coda)]


def configure(model, loops, quantization_hooks):
    from .quantization import QUANTIZATION_CONTEXT

    prepare_projections(model)
    model.config.use_cache = False
    model.config.loopquant_num_steps = loops
    model._loopquant_num_loops = loops
    if getattr(model, "_loopquant_forced_forward", False):
        return
    original = model.forward
    recurrent = model.core_block_forward

    @wraps(original)
    def forward(*args, **kwargs):
        kwargs["num_steps"] = loops
        return original(*args, **kwargs)

    @wraps(recurrent)
    def core_forward(x, input_embeds, freqs_cis, mask, past_key_values, block_idx, current_step):
        step = int(current_step)
        if quantization_hooks:
            QUANTIZATION_CONTEXT.current_loop = step
        for linear in getattr(model, "_huginn_low_rank_linears", ()):
            linear.loop_id = step
        return recurrent(x, input_embeds, freqs_cis, mask, past_key_values, block_idx, current_step)

    if quantization_hooks:
        def single_pass(_module, _args):
            QUANTIZATION_CONTEXT.current_loop = 0
        for block in (*model.transformer.prelude, *model.transformer.coda):
            block.register_forward_pre_hook(single_pass)
    model.forward = forward
    model.core_block_forward = core_forward
    model._loopquant_forced_forward = True


def replay(model, block, hidden):
    if block is model.transformer.adapter:
        return block(hidden)
    # With no KV cache, Raven uses the native causal SDPA independent of step_idx.
    return block(hidden, model.freqs_cis[:, :hidden.shape[1]], 0, None, None)


def prepare_trajectory(model, tokens):
    core = model.transformer
    embeds = core.wte(tokens) * model.emb_scale
    freqs = model.freqs_cis[:, :tokens.shape[1]]
    for index, block in enumerate(core.prelude):
        embeds = block(embeds, freqs, index, None, None)
    # A shared noise draw gives the student and teacher the same initial state
    # when LCTC measures drift. Ordinary inference uses Raven's native sampler.
    devices = [embeds.device] if embeds.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(0)
        if embeds.is_cuda:
            torch.cuda.default_generators[embeds.device.index].manual_seed(0)
        state = model.initialize_state(embeds)
    return state, (embeds, freqs)


def run_step(model, state, loop, metadata):
    embeds, freqs = metadata
    index = len(model.transformer.prelude) + loop * len(model.transformer.core_block) - 1
    return model.core_block_forward(state, embeds, freqs, None, None, torch.tensor(index), loop)[0]


def rotate(model, rotation):
    """Change residual basis through Raven's shared embeddings, injection and sandwich norms."""
    from .quantization import _RotatedRMSNorm

    prepare_projections(model)
    core = model.transformer

    def rotate_input(module):
        module.weight.copy_(module.weight.double() @ rotation)

    def rotate_output(module):
        module.weight.copy_(rotation.T @ module.weight.double())
        if module.bias is not None:
            module.bias.copy_(module.bias.double() @ rotation)

    rotate_input(core.wte)
    if model.lm_head.weight is not core.wte.weight:
        rotate_input(model.lm_head)
    injection = core.adapter.injection_proj
    halves = injection.weight.double().chunk(2, dim=1)
    injection.weight.copy_(torch.cat([part @ rotation for part in halves], dim=1))
    rotate_output(injection)
    for block in (*core.prelude, *core.core_block, *core.coda):
        for packed in (block.attn.Wqkv, block.mlp.fc):
            for name in packed.names:
                rotate_input(getattr(packed, name))
        rotate_output(block.attn.proj.o_proj)
        rotate_output(block.mlp.proj.down_proj)
        for name in ("norm_1", "norm_2", "norm_3", "norm_4"):
            setattr(block, name, _RotatedRMSNorm(getattr(block, name), rotation))
    core.ln_f = _RotatedRMSNorm(core.ln_f, rotation)


def bind_rotated_state(model):
    original = model.initialize_state

    @wraps(original)
    def initialize_state(*args, **kwargs):
        state = original(*args, **kwargs)
        return (state.float() @ model._loopquant_rotation.float()).to(state.dtype)

    model.initialize_state = initialize_state
