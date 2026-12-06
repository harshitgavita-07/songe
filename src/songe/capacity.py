"""What this machine can train, roughly: one line for the dashboard.

Measured per model, the training window is exact (sleep.calibration_state.
training_window). Before any model is measured, and for models not yet tried,
people still want to know what size of model this machine can train at all.
That is an estimate from the training device's memory, calibrated against
measurements (docs: research FINDINGS), and shown only as "about".

Rule of thumb for a dense model trained in 4-bit with LoRA at a 4k window:
memory needed ~= 0.7 GB per billion parameters + 8 GB working memory.
- NVIDIA/AMD: the GPU's own memory, 90% usable.
- Apple Silicon: memory is shared with macOS and apps and the GPU may use only
  part of it, so about half is usable and the working memory is smaller.
Measured anchors (4k window, 4-bit, LoRA rank 64, peak incl. the allocator's
cache; A100 80 GB grid and an RTX 5090, 2026-11-22): Qwen3.5-4B 6.7 GB,
Qwen3.5-9B 10.1 GB, Qwen2.5-14B 14.2 GB, Qwen3.8-27B 24.6 GB, Qwen2.5-32B
27.7 GB, Qwen2.5-72B 54.1 GB: about 0.7 GB per billion + 5 GB, so the rule
above is slightly conservative. Macs: 3-8B models train on a 24 GB M4.
"""

import time

GB = 1e9
_CACHE = {"at": 0.0, "value": None}


def trainable_billions(kind, memory_bytes):
    """Largest dense model (billions of parameters) this device can train in
    4-bit, roughly; None when it cannot train at all."""
    gb = memory_bytes / GB
    if kind in {"cuda", "rocm"}:
        size = (0.9 * gb - 8) / 0.7
    elif kind == "metal":
        size = (0.5 * gb - 6) / 0.7
    else:
        return None
    return max(0, int(size))


def machine(platform, config=None, max_age=60.0):
    """{name, kind, memory_gb, gpus, gpu_index, trains_up_to_b} for the
    training device, cached for max_age seconds (GPU queries are not free)."""
    now = time.monotonic()
    if _CACHE["value"] is not None and now - _CACHE["at"] < max_age:
        return _CACHE["value"]
    try:
        accelerators = platform.accelerators()
    except Exception:  # noqa: BLE001 - the dashboard line is optional
        accelerators = []
    device = "auto"
    if config is not None:
        device = (getattr(config, "torch_options", None) or {}).get("device", "auto")
    gpus = [a for a in accelerators if a.kind in {"cuda", "rocm"}]
    index = int(device.partition(":")[2] or 0) if device.startswith(("cuda", "rocm")) else 0
    if gpus:
        chosen = gpus[min(index, len(gpus) - 1)]
    else:
        chosen = next((a for a in accelerators if a.kind == "metal"), None)
    if chosen is None:
        value = {"name": accelerators[0].name if accelerators else "CPU", "kind": "cpu",
                 "memory_gb": None, "gpus": 0, "gpu_index": None, "trains_up_to_b": None}
    else:
        value = {
            "name": chosen.name,
            "kind": chosen.kind,
            "memory_gb": round(chosen.memory_total / 2**30) if chosen.memory_total else None,
            "gpus": len(gpus),
            "gpu_index": gpus.index(chosen) if chosen in gpus else None,
            "trains_up_to_b": trainable_billions(chosen.kind, chosen.memory_total)
            if chosen.memory_total else None,
        }
    _CACHE.update(at=now, value=value)
    return value


_GPUS = {"at": 0.0, "value": None}


def gpu_choice(config, platform=None, max_age=60.0):
    """The Deep Dream panel's GPU chooser for one model, or None on a machine
    with fewer than two GPUs: every GPU {id, name, free_gb, total_gb}, the
    ones chosen ("all" or ids), and the ones a Deep Dream would train on
    (ids), decided by the memory guard's own rule (memory.TrainingPlatform).
    GPU readings are cached for max_age seconds (they are not free)."""
    from types import SimpleNamespace

    from .memory import TrainingPlatform

    now = time.monotonic()
    if _GPUS["value"] is None or now - _GPUS["at"] >= max_age:
        if platform is None:
            from .platform import current

            platform = current()
        try:
            found = platform.accelerators()
        except Exception:  # noqa: BLE001 - the chooser is optional
            found = []
        _GPUS.update(at=now, value=(platform.name, found))
    name, found = _GPUS["value"]
    cards = [a for a in found if a.kind in {"cuda", "rocm"}]
    if len(cards) < 2:
        return None
    ids = [a.identifier or str(i) for i, a in enumerate(cards)]
    try:
        watched = TrainingPlatform(SimpleNamespace(name=name, accelerators=lambda: found), config)
        uses = [ids[i] for i in watched.indices if i < len(ids)]
    except (OSError, ValueError):
        uses = []
    # Whether the GPUs it trains on hold the model as it is (bf16), or it is
    # loaded in 4-bit there (backends/torch.py needs_4bit, on total memory).
    fits = None
    try:
        from .artifacts.storage import tensor_sizes

        need = tensor_sizes(config.model, 1)[0]
        held = sum(cards[ids.index(u)].memory_total for u in uses) * getattr(config, "memory_fraction", 1.0)
        fits = bool(need) and need <= held if uses else None
    except Exception:  # noqa: BLE001 - unknown: the panel says nothing about it
        fits = None
    chosen = (getattr(config, "torch_options", None) or {}).get("gpus", "all")
    return {
        "cards": [
            {"id": ids[i], "name": a.name,
             "free_gb": round(a.memory_free / 2**30, 1) if a.memory_free else None,
             "total_gb": round(a.memory_total / 2**30) if a.memory_total else None}
            for i, a in enumerate(cards)
        ],
        "chosen": "all" if chosen in (None, "all") else list(chosen),
        "uses": uses,
        "fits": fits,
    }


def model_billions(ref):
    """A local model's parameters in billions, from file headers only (no
    weights loaded); None when they cannot be read. Mixture-of-experts models
    count every expert (LFM2.5-8B-A1B is 8B): training loads them all."""
    from pathlib import Path

    path = Path(ref.path)
    try:
        if path.is_file() and ref.format == "gguf":
            from .models.gguf import read_gguf

            return read_gguf(path).parameters / GB or None
        if path.is_dir():
            from .artifacts.storage import tensor_sizes

            # bf16 bytes of the unpacked weights: two per parameter. A folder
            # it cannot unpack counts its file bytes, which only overstates.
            return tensor_sizes(path, 1)[0] / 2 / GB or None
    except Exception:  # noqa: BLE001 - an unreadable model is just unknown
        return None
    return None


def too_big_to_train(platform, ref, config=None):
    """(model billions, machine limit in billions) when ref is larger than
    this machine can train by the rule of thumb above, else None (it fits,
    or its size or the machine's limit is unknown).

    The limit comes from total memory, not memory free right now: free
    memory moves by gigabytes as apps and the model server load and unload,
    so a choice made once at init on a momentary reading would be arbitrary.
    What is free at the time is the live memory guard's job, every time
    Songe measures or trains."""
    limit = machine(platform, config, max_age=0)["trains_up_to_b"]
    if limit is None:
        return None
    billions = model_billions(ref)
    if billions is None or billions <= limit:
        return None
    return billions, limit
