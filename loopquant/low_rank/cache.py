"""Immutable teacher trajectories and separately keyed calibration statistics."""

import hashlib
import inspect
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import tempfile
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from ..evaluation_results import save_json
from ..data import tokenizer_fingerprint
from ..models import block_schedule
from .adapter import run_block
from .modules import TARGETS
from .quantization import activation_bits, fit_clip, quantize_activation
from .rotation import block_hadamard_transform, rotate_weight, validate_block_hadamard

CACHE_VERSION = 1


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:24]


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_tensor(digest, tensor):
    digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    digest.update(memoryview(raw))


def original_linears(block):
    return {name: module for name, module in block.named_modules()
            if isinstance(module, torch.nn.Linear) and name.rsplit(".", 1)[-1] in TARGETS}


class TeacherCache:
    def __init__(self, directory, manifest, hit):
        self.directory, self.manifest, self.hit = Path(directory), manifest, hit

    def read(self, block, loop, sample):
        name = f"teacher/block_{block:03d}/loop_{loop:02d}/shard_{sample:05d}.safetensors"
        path = self.directory / name
        if name not in self.manifest["files"] or checksum(path) != self.manifest["files"][name]:
            raise ValueError(f"teacher cache is missing or corrupt: {path}")
        return load_file(path)

    def weights(self, block):
        name = f"teacher/block_{block:03d}/weights.safetensors"
        path = self.directory / name
        if checksum(path) != self.manifest["files"][name]:
            raise ValueError(f"teacher weight cache is corrupt: {path}")
        return load_file(path)


@torch.no_grad()
def prepare_teacher_cache(model, tokenizer, sequences, config, device, logger):
    schedule = block_schedule(model, config.num_loops)
    logger.info("[LowRank] Fingerprinting FP teacher weights and calibration tokens")
    batch_size = min(config.calibration["batch_size"], len(sequences))
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        _hash_tensor(digest, tensor)
    tokens_digest = hashlib.sha256()
    _hash_tensor(tokens_digest, sequences)
    source_file = inspect.getsourcefile(type(model))
    identity = {
        "version": CACHE_VERSION, "weights": digest.hexdigest(), "tokens": tokens_digest.hexdigest(),
        "config": model.config.to_dict(), "num_loops": config.num_loops,
        "dtype": str(next(model.parameters()).dtype), "source_code": checksum(source_file) if source_file else None,
        "torch": torch.__version__,
        "tokenizer": tokenizer_fingerprint(tokenizer),
        "matmul_precision": torch.get_float32_matmul_precision(),
    }
    # Batched GEMMs can change rounding. Keep their caches distinct, while
    # retaining the identity of existing single-sample teacher caches.
    if batch_size > 1:
        identity["collection_batch_size"] = batch_size
    key = fingerprint(identity)
    model_key = re.sub(r"[^\w.-]", "_", config.model_key or config.model_variant or "ouro")
    directory = Path(config.calibration["cache_dir"]).expanduser().resolve() / model_key / key
    manifest_path = directory / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["identity"] != json.loads(json.dumps(identity, default=str)):
            raise ValueError("teacher cache identity mismatch")
        logger.info("[LowRank] Reusing teacher cache: %s", directory)
        return TeacherCache(directory, manifest, True)
    directory.parent.mkdir(parents=True, exist_ok=True)
    logger.info("[LowRank] Collecting FP teacher trajectories: %s", directory)
    with tempfile.TemporaryDirectory(prefix=".teacher-", dir=directory.parent) as temporary:
        staging = Path(temporary)
        manifest = {"identity": identity, "files": {}, "num_samples": len(sequences),
                    "num_blocks": len(schedule), "num_loops": config.num_loops,
                    "collection_batch_size": batch_size}

        def write(name, tensors):
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            save_file({key: value.detach().cpu().contiguous() for key, value in tensors.items()}, path)
            manifest["files"][name] = checksum(path)

        def write_batch(block, loop, start, hidden, output):
            for offset in range(hidden.shape[0]):
                write(f"teacher/block_{block:03d}/loop_{loop:02d}/shard_{start + offset:05d}.safetensors",
                      {"input": hidden[offset:offset + 1], "output": output[offset:offset + 1]})

        write("tokens.safetensors", {"input_ids": sequences})
        pending, counters, handles = {}, {}, []
        writes = deque()
        sample = 0
        logger.info("[LowRank] Caching original projection weights: %d blocks", len(schedule))
        for index, (block, _) in enumerate(schedule):
            linears = original_linears(block)
            if not linears:
                raise ValueError(f"block {index} has no supported projection linears")
            write(f"teacher/block_{index:03d}/weights.safetensors",
                  {name: module.weight for name, module in linears.items()})

            def pre_hook(_block, args, kwargs, block_id=index):
                # At most two batches of block states wait for disk, plus the
                # current block. A slow filesystem cannot consume unbounded RAM.
                if len(writes) >= 2:
                    writes.popleft().result()
                loop = int(kwargs.get("current_ut", kwargs.get("loop_idx", counters.get(block_id, 0))))
                counters[block_id] = loop + 1
                hidden = args[0] if args else kwargs["hidden_states"]
                pending[block_id] = (loop, hidden.detach().to("cpu", copy=True))

            def post_hook(_block, _args, _kwargs, output, block_id=index):
                loop, hidden = pending.pop(block_id)
                value = output[0] if isinstance(output, tuple) else output
                # Take immutable snapshots before returning to model code. Disk
                # serialization/checksums run off the forward path; D2H stays
                # synchronous so the writer never reads an unfinished transfer.
                value = value.detach().to("cpu", copy=True).contiguous()
                writes.append(writer.submit(write_batch, block_id, loop, sample, hidden, value))

            handles.append(block.register_forward_pre_hook(pre_hook, with_kwargs=True))
            handles.append(block.register_forward_hook(post_hook, with_kwargs=True))
        try:
            # Decoder hooks need every token's state, but not vocabulary logits.
            # Ouro exposes this option on the outer CausalLM forward.
            forward_options = {"use_cache": False}
            if "logits_to_keep" in inspect.signature(model.forward).parameters:
                forward_options["logits_to_keep"] = 1
            started = time.perf_counter()
            logger.info("[LowRank] FP collection: samples=%d batch_size=%d", len(sequences), batch_size)
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="teacher-cache") as writer:
                for sample in range(0, len(sequences), batch_size):
                    counters.clear()
                    ids = sequences[sample:sample + batch_size].to(device)
                    model(input_ids=ids, **forward_options)
                    if any(counters.get(index) != loops for index, (_, loops) in enumerate(schedule)):
                        raise ValueError("teacher did not execute every configured loop/block")
                    completed = sample + len(ids)
                    logger.info("[LowRank] FP samples=%d/%d elapsed=%.1fs (disk writes may be pending)",
                                completed, len(sequences), time.perf_counter() - started)
                while writes:
                    writes.popleft().result()
            logger.info("[LowRank] FP cache written: samples=%d elapsed=%.1fs", len(sequences),
                        time.perf_counter() - started)
        finally:
            for handle in handles:
                handle.remove()
        save_json(staging / "manifest.json", manifest)
        try:
            staging.rename(directory)
        except FileExistsError:
            # A concurrent run may have completed the same immutable cache.
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing["identity"] != json.loads(json.dumps(identity, default=str)):
                raise ValueError("concurrent teacher cache identity mismatch")
            return TeacherCache(directory, existing, True)
    return TeacherCache(directory, manifest, False)


def _load_stat(path, description):
    sidecar = path.with_suffix(".json")
    if not sidecar.is_file() or not path.is_file():
        return None
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    if metadata["description"] != description or checksum(path) != metadata["checksum"]:
        raise ValueError(f"invalid calibration statistics cache: {path}")
    return load_file(path)


def _save_stat(path, tensors, description):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".statistics-", dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        save_file({key: value.cpu().contiguous() for key, value in tensors.items()}, staged)
        staged.replace(path)
    save_json(path.with_suffix(".json"), {"description": description, "checksum": checksum(path)})


@torch.no_grad()
def _replay_teacher(model, block_index, teacher, config, device, observe):
    """Replay only the FP block, with the original collection batch shapes."""
    block = block_schedule(model, config.num_loops)[block_index][0]
    cap = config.method["solver"]["statistics_tokens_per_loop"]
    batch_size = teacher.manifest.get("collection_batch_size", 1)
    loop, total = 0, 0
    handles = []
    for name, module in original_linears(block).items():
        def hook(linear, args, output, key=name):
            value = args[0].detach().reshape(-1, linear.in_features)
            target = output.detach().reshape(-1, linear.out_features)
            stop = len(value) if cap is None else max(0, cap - total)
            observe(key, linear, loop, value[:stop], target[:stop])
        handles.append(module.register_forward_hook(hook))
    try:
        for loop in range(config.num_loops):
            total = 0
            for start in range(0, teacher.manifest["num_samples"], batch_size):
                if cap is not None and total >= cap:
                    break
                stop = min(start + batch_size, teacher.manifest["num_samples"])
                hidden = torch.cat([teacher.read(block_index, loop, sample)["input"]
                                    for sample in range(start, stop)]).to(device)
                run_block(model, block, hidden, loop)
                total += hidden.numel() // hidden.shape[-1]
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def block_statistics(model, block_index, teacher, config, device):
    """FP64 per-loop Grams and moments of R0=Y-W0 Z, with fixed clips."""
    act = config.method["activation"]
    bits, group = activation_bits(config), config.quantization["group_size"]
    rotation = config.method.get("rotation", {})
    rotation_enabled = bool(rotation.get("enabled", False))
    rotation_block_size = int(rotation.get("block_size", 32))
    rotation_seed = int(rotation.get("seed", 42))
    # Version 2 keeps activation rounding in the teacher/inference dtype. Old
    # FP-X Hessians and FP32 clipping statistics cannot stand in for these Zs.
    description = {"version": 2, "bits": bits, "group_size": group, "grid": act,
                   "tokens_per_loop": config.method["solver"]["statistics_tokens_per_loop"],
                   "rotation_implementation": "signed_block_hadamard_v1",
                   "rotation": {"enabled": rotation_enabled,
                                "block_size": rotation_block_size,
                                "seed": rotation_seed}}
    filename = f"block_{block_index:03d}.safetensors"
    cpath = teacher.directory / "activation_clip" / fingerprint(description) / filename
    clips = _load_stat(cpath, description)
    modules = original_linears(block_schedule(model, config.num_loops)[block_index][0])
    if rotation_enabled:
        for module in modules.values():
            validate_block_hadamard(module.in_features, rotation_block_size)
    if clips is None:
        count = int(round((act["clip_max"] - act["clip_min"]) / act["clip_step"])) + 1
        ratios = [min(act["clip_max"], act["clip_min"] + i * act["clip_step"]) for i in range(count)]
        if ratios[-1] < act["clip_max"] - 1e-8:
            ratios.append(act["clip_max"])
        errors = {name: torch.zeros(config.num_loops, len(ratios), device=device) for name in modules}

        def collect_clip(name, module, loop, value, target):
            if rotation_enabled:
                value = block_hadamard_transform(value, rotation_block_size, rotation_seed)
            errors[name][loop] += fit_clip(value, bits, group, ratios)

        _replay_teacher(model, block_index, teacher, config, device, collect_clip)
        grid = torch.tensor(ratios, device=device)
        clips = {name: grid[value.argmin(-1)].cpu() for name, value in errors.items()}
        _save_stat(cpath, clips, description)
        del errors

    # Keep the teacher and clip keys intact. Old FP32 Y moments cannot recover
    # their lost accuracy by casting, so residual statistics get a fresh key.
    description = {**description, "version": 4,
                   "low_rank_input": config.method["low_rank_input"],
                   "clips": {name: value.tolist() for name, value in clips.items()},
                   "target": "fp_linear_output_without_bias_minus_teacher_weight_rotated_z",
                   "accumulation_dtype": "float64"}
    path = teacher.directory / "linear_statistics" / fingerprint(description) / filename
    cached = _load_stat(path, description)
    fields = ("hessian", "residual_cross", "residual_energy", "num_tokens",
              "low_rank_hessian", "input_cross", "low_rank_cross")
    if cached is not None:
        return {name: {field: cached[f"{name}.{field}"] for field in fields} for name in modules}, clips

    loops = config.num_loops
    # The six Raven passes need more FP64 moments than fit on one A800.
    # Replay already visits loops in order, so only the active loop needs VRAM.
    stream_loops = config.model_family == "huginn" and torch.device(device).type == "cuda"
    def allocate(*shape, dtype=torch.float64):
        if not stream_loops:
            return torch.zeros(shape, device=device, dtype=dtype)
        # Keep large banks file-backed and reclaimable under the job's host RAM limit.
        with tempfile.TemporaryFile(dir=teacher.directory) as scratch:
            np_dtype = np.float64 if dtype == torch.float64 else np.int64
            return torch.from_numpy(np.memmap(scratch, dtype=np_dtype, mode="w+", shape=shape))

    statistics = {name: {
        "hessian": allocate(loops, module.in_features, module.in_features),
        "residual_cross": allocate(loops, module.out_features, module.in_features),
        "low_rank_hessian": allocate(loops, module.in_features, module.in_features),
        "input_cross": allocate(loops, module.in_features, module.in_features),
        "low_rank_cross": allocate(loops, module.out_features, module.in_features),
        "residual_energy": allocate(loops),
        "num_tokens": allocate(loops, dtype=torch.int64),
    } for name, module in modules.items()}
    device_clips = {name: value.to(device) for name, value in clips.items()}
    teacher_weights = teacher.weights(block_index)
    references = {}
    for name, module in modules.items():
        # Always use the immutable FP teacher snapshot. This remains correct if
        # statistics are collected after another pass has already replaced a
        # module weight with a quantized/rotated candidate.
        reference = teacher_weights[name].to(device=module.weight.device, dtype=module.weight.dtype)
        if rotation_enabled:
            reference = rotate_weight(reference, rotation_block_size, rotation_seed)
        references[name] = reference.double()

    active = {}
    active_loop = None

    def flush():
        for name, entries in active.items():
            count = entries["num_tokens"].item()
            if count == 0:
                raise ValueError("no calibration tokens collected for a loop")
            for field, tensor in entries.items():
                if field != "num_tokens":
                    tensor.div_(count)
                statistics[name][field][active_loop].copy_(tensor)
        active.clear()

    def collect_statistics(name, module, loop, value, target):
        nonlocal active_loop
        if stream_loops and loop != active_loop:
            flush()
            active_loop = loop
        if stream_loops and name not in active:
            active[name] = {key: torch.zeros_like(tensor[loop], device=device)
                            for key, tensor in statistics[name].items()}
        x = value.double()
        if rotation_enabled:
            value = block_hadamard_transform(value, rotation_block_size, rotation_seed)
        z = quantize_activation(value, bits, group, device_clips[name][loop]).double()
        if config.method["low_rank_input"] == "quantized":
            x = z
        y = target.double()
        if module.bias is not None:
            y = y - module.bias.double()
        residual = y - z @ references[name].T
        current = active[name] if stream_loops else {key: tensor[loop] for key, tensor in statistics[name].items()}
        current["hessian"].addmm_(z.T, z)
        current["residual_cross"].addmm_(residual.T, z)
        current["low_rank_hessian"].addmm_(x.T, x)
        current["input_cross"].addmm_(x.T, z)
        current["low_rank_cross"].addmm_(residual.T, x)
        current["residual_energy"].add_(residual.square().sum())
        current["num_tokens"].add_(len(z))

    _replay_teacher(model, block_index, teacher, config, device, collect_statistics)
    flush()
    if stream_loops:
        return statistics, clips
    for current in statistics.values():
        counts = current["num_tokens"]
        if (counts == 0).any():
            raise ValueError("no calibration tokens collected for a loop")
        current["hessian"] /= counts[:, None, None]
        current["residual_cross"] /= counts[:, None, None]
        for key in ("low_rank_hessian", "input_cross", "low_rank_cross"):
            current[key] /= counts[:, None, None]
        current["residual_energy"] /= counts
    flat = {f"{name}.{field}": value.cpu() for name, current in statistics.items()
            for field, value in current.items()}
    _save_stat(path, flat, description)
    return {name: {field: flat[f"{name}.{field}"] for field in fields} for name in modules}, clips
