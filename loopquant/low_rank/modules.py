"""A shared fake-quantized base plus frozen per-loop low-rank factors."""

from functools import wraps

import torch
from torch import nn
from torch.nn import functional as F

from ..grouping import GroupSize, validate_input_width
from ..models import block_schedule
from .quantization import activation_bits, quantize_activation
from .rotation import block_hadamard_transform, validate_block_hadamard

from ..quantization import TARGET_SUFFIXES as TARGETS


class LowRankLinear(nn.Module):
    def __init__(self, linear, *, num_loops, rank_step, sharing, activation_bits,
                 group_size: GroupSize = 32, rotation_enabled=False,
                 rotation_block_size=32, rotation_seed=42, low_rank_input="full_precision"):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        if isinstance(rank_step, bool) or not isinstance(rank_step, int) or rank_step < 0:
            raise ValueError("rank_step must be a nonnegative integer")
        rank = num_loops * rank_step if sharing == "prefix" else rank_step
        if rank > min(self.in_features, self.out_features):
            raise ValueError(f"active rank exceeds linear dimensions: {self.in_features}, {self.out_features}")
        self.weight, self.bias = linear.weight, linear.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.num_loops, self.rank_step, self.sharing = int(num_loops), int(rank_step), sharing
        if isinstance(activation_bits, bool) or not isinstance(activation_bits, int) or activation_bits not in (4, 8):
            raise ValueError("low_rank requires a uniform activation precision of 4 or 8 bits")
        validate_input_width(self.in_features, group_size, name="low-rank input width")
        if rotation_enabled:
            validate_block_hadamard(self.in_features, int(rotation_block_size))
        self.activation_bits, self.group_size = activation_bits, group_size
        self.rotation_enabled = bool(rotation_enabled)
        self.rotation_block_size = int(rotation_block_size)
        self.rotation_seed = int(rotation_seed)
        if low_rank_input not in ("full_precision", "quantized"):
            raise ValueError("invalid low_rank_input")
        self.low_rank_input = low_rank_input
        self.loop_id = 0
        self.register_buffer("clip_ratios", torch.ones(num_loops, device=linear.weight.device, dtype=torch.float32))
        banks = num_loops if rank_step else 0
        self.A = nn.ParameterList([nn.Parameter(linear.weight.new_zeros(rank_step, self.in_features), requires_grad=False)
                                   for _ in range(banks)])
        self.B = nn.ParameterList([nn.Parameter(linear.weight.new_zeros(self.out_features, rank_step), requires_grad=False)
                                   for _ in range(banks)])
        self._inference_cache = None

    def _apply(self, function, recurse=True):
        self._inference_cache = None
        return super()._apply(function, recurse)

    def factors(self, loop):
        if self.sharing == "independent":
            return self.A[loop], self.B[loop]
        if self._inference_cache is not None:
            return self._inference_cache[loop]
        matrices = (torch.cat(tuple(self.A), 0), torch.cat(tuple(self.B), 1))
        rank = (loop + 1) * self.rank_step
        return matrices[0][:rank], matrices[1][:, :rank]

    def forward_at_loop(self, value, loop):
        original = value
        if self.rotation_enabled:
            value = block_hadamard_transform(value, self.rotation_block_size, self.rotation_seed)
        value = quantize_activation(value, self.activation_bits, self.group_size, self.clip_ratios[loop])
        if self.rank_step == 0:
            return F.linear(value, self.weight, self.bias)
        a, b = self.factors(loop)
        low_rank_value = original if self.low_rank_input == "full_precision" else value
        correction = F.linear(F.linear(low_rank_value, a.contiguous()), b.contiguous())
        return F.linear(value, self.weight, self.bias) + correction

    def forward(self, value):
        return self.forward_at_loop(value, self.loop_id)

    @torch.no_grad()
    def prepare_inference(self):
        if self.sharing == "prefix" and self.rank_step:
            a, b = torch.cat(tuple(self.A), 0), torch.cat(tuple(self.B), 1)
            self._inference_cache = {
                loop: (a[:(loop + 1) * self.rank_step], b[:, :(loop + 1) * self.rank_step].contiguous())
                for loop in range(self.num_loops)}


def iter_linears(block):
    return ((name, module) for name, module in block.named_modules() if isinstance(module, LowRankLinear))


def bind_loop_indices(model):
    """Bind Ouro current_ut locally, without the original quantization context."""
    if model.config.model_type == "huginn_raven":
        core = model.transformer
        model._huginn_low_rank_linears = tuple(m for block in (core.adapter, *core.core_block)
                                              for _, m in iter_linears(block))
        return
    for block in model.model.layers:
        if getattr(block, "_low_rank_bound", False):
            continue
        original = block.forward
        modules = tuple(module for _, module in iter_linears(block))

        def bind(function, linears):
            @wraps(function)
            def forward(*args, **kwargs):
                loop = int(kwargs.get("current_ut", kwargs.get("loop_idx", 0)))
                for linear in linears:
                    if not 0 <= loop < linear.num_loops:
                        raise ValueError("current_ut is outside the saved loop range")
                    linear.loop_id = loop
                return function(*args, **kwargs)
            return forward

        block.forward = bind(original, modules)
        block._low_rank_bound = True


def wrap_linears(model, config):
    if model.config.model_type == "huginn_raven":
        from ..huginn import prepare_projections
        prepare_projections(model)
    bits = activation_bits(config)
    rotation = config.method.get("rotation", {})
    rotation_enabled = bool(rotation.get("enabled", False))
    rotation_block_size = int(rotation.get("block_size", 32))
    rotation_seed = int(rotation.get("seed", 42))
    for block, loops in block_schedule(model, config.num_loops):
        for name, module in list(block.named_modules()):
            if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in TARGETS:
                block.set_submodule(name, LowRankLinear(
                    module, num_loops=loops, rank_step=config.method["rank_step"],
                    sharing=config.method["sharing"], activation_bits=bits,
                    group_size=config.quantization["group_size"],
                    rotation_enabled=rotation_enabled,
                    rotation_block_size=rotation_block_size,
                    rotation_seed=rotation_seed, low_rank_input=config.method["low_rank_input"]))
    bind_loop_indices(model)


def prepare_inference(model):
    for module in model.modules():
        if isinstance(module, LowRankLinear):
            module.prepare_inference()
