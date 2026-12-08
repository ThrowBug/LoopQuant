"""Low-rank structure metadata; shared checkpoint I/O preserves exact tensors."""

from pathlib import Path
from copy import deepcopy

from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from ..config import LoopQuantConfig
from ..grouping import validate_group_size
from ..models import block_schedule, configure_looped_model, configured_loop_count
from .modules import LowRankLinear, wrap_linears, prepare_inference
from .quantization import activation_bits


def _checkpoint_config(values):
    """Migrate obsolete fitting metadata only when reading old snapshots.

    New quantization YAMLs remain strict. Saved Q/A/B and prefix inference do
    not depend on the removed optimizer or on how the original Hessian was fit.
    """
    values = deepcopy(values)
    method = values["method"]
    # Missing input semantics belong to pre-dual-input checkpoints. Never
    # reinterpret their saved A/B as acting on original FP activations.
    method.setdefault("low_rank_input", "quantized")
    solver = method.get("solver", {})
    # Obsolete fitting options do not affect the saved tensors or inference.
    solver.pop("coordinate_sweeps", None)
    if "q_damping_target" in solver:
        solver.setdefault("quantized_damping_target", solver.pop("q_damping_target"))
    if solver.get("weight_update") == "gptaq":
        solver["weight_update"] = "residual_compensation"
    if "solver" not in method and ("optimization" in method or "gptq" in method):
        method.pop("optimization", None)
        method.pop("gptq", None)
        method.setdefault("sharing", "prefix")
    return LoopQuantConfig.from_dict(values)


def save_checkpoint(model, tokenizer, path, *, quantization_config=None, max_shard_bytes=1_000_000_000):
    from ..checkpoint import _runtime_state, _publish_checkpoint
    target = Path(path).expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"checkpoint already exists: {target}")
    if max_shard_bytes <= 0:
        raise ValueError("max_shard_bytes must be positive")
    config = _checkpoint_config(quantization_config or model._low_rank_config)
    modules = [module for module in model.modules() if isinstance(module, LowRankLinear)]
    if not modules or any(module.num_loops != loops for block, loops in block_schedule(model, config.num_loops)
                          for module in block.modules() if isinstance(module, LowRankLinear)):
        raise ValueError("low_rank structure does not match checkpoint configuration")
    bits = activation_bits(config)
    allocation = (bits,) * config.num_loops
    rotation = config.method.get("rotation", {})
    rotation_enabled = bool(rotation.get("enabled", False))
    rotation_block_size = int(rotation.get("block_size", 32))
    rotation_seed = int(rotation.get("seed", 42))
    if (configured_loop_count(model.config) != config.num_loops or tuple(model._loopquant_allocation) != allocation
            or any(module.sharing != config.method["sharing"] or module.rank_step != config.method["rank_step"]
                   or module.group_size != config.quantization["group_size"] or module.activation_bits != bits
                   or module.rotation_enabled != rotation_enabled
                   or module.rotation_block_size != rotation_block_size
                   or module.rotation_seed != rotation_seed
                   or module.low_rank_input != config.method["low_rank_input"]
                   for module in modules)):
        raise ValueError("low_rank runtime and checkpoint configuration disagree")
    if any(parameter.requires_grad for module in modules for bank in (module.A, module.B) for parameter in bank):
        raise ValueError("freeze low_rank increments before saving")
    state, runtime = _runtime_state(model)
    manifest = {
        "format": "low-rank-fake-quantized", "format_version": 1, "algorithm": "low_rank",
        "fake_quantization": True, "num_loops": config.num_loops,
        "low_rank_input": config.method["low_rank_input"],
        "allocation": list(model._loopquant_allocation), "quantization_config": config.to_dict(),
        "rank_schedule": ([(loop + 1) * config.method["rank_step"] for loop in range(config.num_loops)]
                          if config.method["sharing"] == "prefix" else [config.method["rank_step"]] * config.num_loops),
        "linears": [{"path": name, "in_features": module.in_features, "out_features": module.out_features,
                     "sharing": module.sharing, "rank_step": module.rank_step, "group_size": module.group_size}
                    for name, module in model.named_modules() if isinstance(module, LowRankLinear)],
        # low_rank rotations are generated from compact metadata and are not
        # model-level tensors. Keep has_rotation=False for the generic
        # checkpoint loader's legacy tensor contract.
        "has_rotation": False,
        "has_activation_rotation": rotation_enabled,
        "rotation": {"enabled": rotation_enabled,
                      "block_size": rotation_block_size,
                      "seed": rotation_seed},
        "attn_implementation": getattr(model.config, "_attn_implementation", None),
        "model_source": getattr(model, "_loopquant_model_path", None), **runtime,
    }
    return _publish_checkpoint(model, tokenizer, target, state, manifest, max_shard_bytes)


def restore_structure(model, manifest):
    config = _checkpoint_config(manifest["quantization_config"])
    if config.algorithm != "low_rank" or config.num_loops != manifest["num_loops"]:
        raise ValueError("low_rank manifest and method configuration disagree")
    if manifest.get("low_rank_input", "quantized") != config.method["low_rank_input"]:
        raise ValueError("low_rank input metadata disagrees")
    if [activation_bits(config)] * config.num_loops != manifest["allocation"]:
        raise ValueError("low_rank activation allocation metadata disagrees")
    ranks = ([(loop + 1) * config.method["rank_step"] for loop in range(config.num_loops)]
             if config.method["sharing"] == "prefix" else [config.method["rank_step"]] * config.num_loops)
    if ranks != manifest["rank_schedule"]:
        raise ValueError("low_rank rank schedule metadata disagrees")
    validate_group_size(config.quantization.get("group_size"), name="checkpoint group_size")
    rotation = config.method.get("rotation", {})
    expected_rotation = {
        "enabled": bool(rotation.get("enabled", False)),
        "block_size": int(rotation.get("block_size", 32)),
        "seed": int(rotation.get("seed", 42)),
    }
    saved_rotation = manifest.get("rotation", expected_rotation)
    normalized_saved_rotation = {
        "enabled": bool(saved_rotation.get("enabled", False)),
        "block_size": int(saved_rotation.get("block_size", 32)),
        "seed": int(saved_rotation.get("seed", 42)),
    }
    if normalized_saved_rotation != expected_rotation:
        raise ValueError("low_rank rotation metadata disagrees")
    if bool(manifest.get("has_activation_rotation", expected_rotation["enabled"])) != expected_rotation["enabled"]:
        raise ValueError("low_rank activation rotation flag disagrees")
    wrap_linears(model, config)
    actual = {name: module for name, module in model.named_modules() if isinstance(module, LowRankLinear)}
    if set(actual) != {spec["path"] for spec in manifest["linears"]}:
        raise ValueError("low_rank checkpoint linear paths differ")
    for spec in manifest["linears"]:
        module = actual[spec["path"]]
        saved = {
            "in_features": spec["in_features"],
            "out_features": spec["out_features"],
            "sharing": spec["sharing"],
            "rank_step": spec["rank_step"],
            # Legacy low-rank snapshots were always the public G32 path and
            # may omit this field. New snapshots preserve explicit null.
            "group_size": spec.get("group_size", 32),
        }
        validate_group_size(saved["group_size"], name=f"checkpoint {spec['path']}.group_size")
        if any(getattr(module, key) != value for key, value in saved.items()):
            raise ValueError(f"low_rank linear metadata differs: {spec['path']}")
    model._quantization_algorithm = "low_rank"
    model._low_rank_config = config.to_dict()
    model._loopquant_num_loops = config.num_loops
    model._loopquant_allocation = tuple(manifest["allocation"])


def load_checkpoint(directory, manifest, *, device):
    from ..checkpoint import restore_checkpoint_tensors
    config = AutoConfig.from_pretrained(directory, trust_remote_code=True, local_files_only=True)
    if configured_loop_count(config) != manifest["num_loops"]:
        raise ValueError("low_rank model config and saved loop count disagree")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True,
                                               attn_implementation=manifest["attn_implementation"])
        restore_structure(model, manifest)
    restore_checkpoint_tensors(model, directory, manifest, device=device)
    configure_looped_model(model, manifest["num_loops"], quantization_hooks=False)
    model._loopquant_model_path = str(directory)
    prepare_inference(model)
    if (directory / "generation_config.json").exists():
        model.generation_config = GenerationConfig.from_pretrained(directory, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(directory, trust_remote_code=True, local_files_only=True)
    return model, tokenizer
