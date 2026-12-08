"""Compact Ouro adapter exposing recurrent invocations to LoopQuant."""

from __future__ import annotations

import sys
from functools import wraps
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .quantization import QUANTIZATION_CONTEXT, QuantizedLinear


def detect_model_family(model_or_path: Any) -> str:
    text = str(model_or_path).lower()
    model_type = str(getattr(getattr(model_or_path, "config", None), "model_type", "")).lower()
    if "ouro" in text or "ouro" in model_type:
        return "ouro"
    if "nanbeige" in text or model_type == "nanbeige":
        return "nanbeige"
    if "huginn" in text or model_type == "huginn_raven":
        return "huginn"
    raise ValueError("unable to identify a supported looped model family")


def configured_loop_count(config):
    if config.model_type == "huginn_raven":
        return int(config.loopquant_num_steps)
    if config.model_type == "nanbeige":
        return int(config.num_loops)
    if config.model_type == "ouro":
        return int(config.total_ut_steps)
    raise ValueError(f"unsupported recurrent architecture: {config.model_type}")


def block_schedule(model, loops):
    if model.config.model_type == "huginn_raven":
        from .huginn import blocks_and_loops
        return blocks_and_loops(model, loops)
    return [(block, loops) for block in model.model.layers]


def nanbeige_block_inputs(core, hidden, attention_mask=None):
    position = torch.arange(hidden.shape[1], device=hidden.device)
    return dict(attention_mask=core._update_causal_mask(attention_mask, hidden, position, None, False),
                position_ids=position.unsqueeze(0), cache_position=position, use_cache=False)


def _patch_ouro_cache_compatibility(model: Any) -> bool:
    """Preserve Ouro's mutable recurrent-cache lists on Transformers 4.55."""
    module = sys.modules.get(type(model).__module__)
    cache_cls = None if module is None else getattr(module, "UniversalTransformerCache", None)
    if cache_cls is None:
        return False
    changed = False
    for name in ("key_cache", "value_cache"):
        inherited = getattr(cache_cls, name, None)
        if isinstance(inherited, property) and inherited.fset is None:
            storage = f"_loopquant_{name}"
            setattr(
                cache_cls,
                name,
                property(
                    lambda instance, key=storage: instance.__dict__.setdefault(key, []),
                    lambda instance, value, key=storage: instance.__dict__.__setitem__(key, value),
                ),
            )
            changed = True
    if "get_mask_sizes" not in cache_cls.__dict__:
        cache_cls.get_mask_sizes = lambda instance, position, layer: (
            int(position.shape[0]) + int(instance.get_seq_length(layer)),
            0,
        )
        changed = True
    if "get_max_cache_shape" not in cache_cls.__dict__:
        cache_cls.get_max_cache_shape = lambda instance, layer_idx=0: -1
        changed = True
    return changed


def register_loop_hooks(model: Any, model_family: str = "ouro") -> None:
    """Track the current recurrent invocation using Ouro's ``current_ut`` argument."""
    if model_family.lower() not in ("ouro", "nanbeige"):
        raise ValueError(f"unsupported decoder family: {model_family}")
    core = getattr(model, "model", model)
    layers = getattr(core, "layers", None)
    if layers is None:
        raise RuntimeError("Ouro adapter expected model.model.layers")
    for layer in layers:
        if getattr(layer, "_loopquant_hooked", False):
            continue
        original = layer.forward

        def make_wrapper(function):
            @wraps(function)
            def wrapped(*args: Any, **kwargs: Any):
                step = kwargs.get("current_ut", kwargs.get("loop_idx", kwargs.get("mhc_loop_idx")))
                if step is not None:
                    QUANTIZATION_CONTEXT.current_loop = int(step)
                return function(*args, **kwargs)

            return wrapped

        layer.forward = make_wrapper(original)
        layer._loopquant_hooked = True
    if not getattr(core, "_loopquant_outer_hooked", False):
        original_core_forward = core.forward

        @wraps(original_core_forward)
        def core_forward(*args: Any, **kwargs: Any):
            QUANTIZATION_CONTEXT.current_loop = 0
            return original_core_forward(*args, **kwargs)

        core.forward = core_forward
        core._loopquant_outer_hooked = True


def iter_quantized_modules(model: Any):
    for name, module in model.named_modules():
        if isinstance(module, QuantizedLinear):
            yield name, module


def load_looped_transformer(
    model_path: str | Path,
    *,
    num_loops: int,
    model_family: str | None = None,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    configure_context: bool = True,
    algorithm: str = "loopquant",
):
    """Load a local/HF Ouro model; teachers must not reset student context."""
    path = Path(model_path).expanduser()
    source = str(path) if path.exists() else str(model_path)
    if not path.exists() and (path.is_absolute() or str(model_path).startswith((".", "~"))):
        raise FileNotFoundError(f"model checkpoint does not exist: {path}")
    config = AutoConfig.from_pretrained(source, trust_remote_code=True)
    declared = "huginn" if config.model_type == "huginn_raven" else config.model_type
    if model_family and model_family.lower() != declared:
        raise ValueError(f"requested {model_family} but checkpoint declares {config.model_type}")
    if config.model_type == "ouro":
        config.total_ut_steps = int(num_loops)
        config.early_exit_threshold = 1.0
    elif config.model_type == "nanbeige":
        if config.num_loops != num_loops:
            raise ValueError("requested loop count differs from the Nanbeige checkpoint")
    elif declared != "huginn":
        raise ValueError(f"unsupported recurrent architecture: {config.model_type}")
    tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        source,
        config=config,
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map=None,
        low_cpu_mem_usage=True,
    )
    model.to(device).eval()
    configure_looped_model(model, num_loops, quantization_hooks=algorithm == "loopquant")
    model._loopquant_model_path = source
    if configure_context and algorithm == "loopquant":
        QUANTIZATION_CONTEXT.configure(int(num_loops))
        QUANTIZATION_CONTEXT.enabled = False
    return model, tokenizer


def configure_looped_model(model, num_loops: int, *, quantization_hooks=True) -> None:
    """Attach Ouro execution wrappers without rotating weights or changing bits."""
    if int(num_loops) <= 0:
        raise ValueError("num_loops must be positive")
    if model.config.model_type == "huginn_raven":
        from .huginn import configure
        configure(model, int(num_loops), quantization_hooks)
        return
    if model.config.model_type == "nanbeige":
        # Nanbeige4.2-3B repeats the entire decoder with one residual stream.
        # LoopSplit, fused n-grams and cross-depth KV require different replay.
        if (model.model._get_num_loops() != num_loops or model.model.ngram_embeddings is not None
                or any(getattr(model.config, flag, False) for flag in
                       ("enable_double_loop_split", "enable_hyper_connection", "enable_depth_attention",
                        "loop_share_kv", "skip_loop_final_norm"))):
            raise ValueError("expected the full-decoder recurrence of Nanbeige4.2-3B")
        model.config.use_cache = False
        model._loopquant_num_loops = int(num_loops)
        if quantization_hooks:
            register_loop_hooks(model, "nanbeige")
        return
    _patch_ouro_cache_compatibility(model)
    model.config.total_ut_steps = int(num_loops)
    model.config.early_exit_threshold = 1.0
    model.config.use_cache = False
    if hasattr(model, "model"):
        model.model.total_ut_steps = int(num_loops)
    model.early_exit_step = int(num_loops) - 1
    model.early_exit_threshold = 1.0
    if getattr(model, "_loopquant_forced_forward", False):
        raise RuntimeError("Ouro execution wrappers already configured")
    original_forward = model.forward

    @wraps(original_forward)
    def forced_forward(*args: Any, **kwargs: Any):
        kwargs.setdefault("exit_at_step", int(num_loops) - 1)
        kwargs.setdefault("exit_threshold", 1.0)
        kwargs.setdefault("use_weighted_exit", False)
        return original_forward(*args, **kwargs)

    model.forward = forced_forward
    model._loopquant_forced_forward = True
    model._loopquant_num_loops = int(num_loops)
    if quantization_hooks:
        register_loop_hooks(model, "ouro")


def load_model_for_evaluation(source, *, num_loops: int, device="cuda:0", dtype=None):
    """Dispatch a LoopQuant snapshot or an original local/Hub model."""
    from .checkpoint import load_quantized_checkpoint, MANIFEST_NAME

    path = Path(source).expanduser()
    if path.is_dir() and (path / MANIFEST_NAME).exists():
        if dtype is not None:
            raise ValueError("quantized checkpoints preserve their saved dtype; omit dtype overrides")
        model, tokenizer = load_quantized_checkpoint(path, device=device, num_loops=num_loops)
        return model, tokenizer, {"mode": "quantized", "model_source": str(path),
                                  "algorithm": getattr(model, "_quantization_algorithm", "loopquant"),
                                  "fake_quantization": True,
                                  "allocation": list(model._loopquant_allocation)}
    model, tokenizer = load_looped_transformer(
        source, device=device, dtype=dtype or torch.bfloat16,
        num_loops=num_loops,
    )
    return model, tokenizer, {"mode": "full_precision", "model_source": str(source),
                              "dtype": str(dtype or torch.bfloat16),
                              "num_loops": model._loopquant_num_loops, "fake_quantization": False}
