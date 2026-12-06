"""Packed BNB storage is not a LoRA matrix; no model runtime is needed."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from songe.artifacts import storage


def checkpoint(root, *, kind="nf4", state=None, split=False):
    """Sparse packed matrix with the same dimensions as a real 27B layer."""
    packed = 6144 * 5120 // 2
    payload = json.dumps(state if state is not None else {
        "quant_type": kind, "shape": [6144, 5120], "dtype": "float16",
    }).encode()
    suffix = f".quant_state.bitsandbytes__{kind}"
    weight = "model.layer.weight"
    tensors = {
        weight: {"dtype": "U8", "shape": [packed, 1], "data_offsets": [0, packed]},
        weight + ".absmax": {"dtype": "U8", "shape": [packed // 64], "data_offsets": [packed, packed + packed // 64]},
    }
    state_header = {weight + suffix: {"dtype": "U8", "shape": [len(payload)], "data_offsets": [0, len(payload)]}}
    if not split:
        state_header[weight + suffix]["data_offsets"] = [packed + packed // 64, packed + packed // 64 + len(payload)]
        tensors.update(state_header)
    header = json.dumps(tensors).encode()
    with (root / "model-1.safetensors").open("wb") as stream:
        stream.write(len(header).to_bytes(8, "little") + header)
        stream.seek(8 + len(header) + packed + packed // 64)
        stream.write(payload if not split else b"\0")
    if split:
        header = json.dumps(state_header).encode()
        (root / "model-2.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + payload)
    (root / "config.json").write_text(json.dumps({"quantization_config": {"load_in_4bit": True, "bnb_4bit_quant_type": kind}}), encoding="utf-8")
    return tensors, weight, suffix


@pytest.mark.parametrize("kind,split", [("nf4", False), ("fp4", False), ("nf4", True)])
def test_original_bnb_geometry_admits_a_realistic_disk(tmp_path, monkeypatch, kind, split):
    checkpoint(tmp_path, kind=kind, split=split)
    dense, adapter = storage.tensor_sizes(tmp_path, 16)
    assert dense == 6144 * 5120 * 2
    assert adapter == 16 * (6144 + 5120) * 4 == 720896
    # Two generations of weights/moments plus the final adapter fit; the old
    # packed [15728640, 1] estimate asked for over 7 GB for this one layer.
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda _: SimpleNamespace(total=10**9, free=100_000_000))
    storage.preflight([(tmp_path, 7 * adapter)])
    with pytest.raises(storage.DiskSpace):
        storage.preflight([(tmp_path, 7 * adapter + 100_000_000)])


@pytest.mark.parametrize("state", [{"shape": []}, {"shape": [-1, 2]}, {"shape": [True, 2]}, {"shape": [1, 2]}, {"shape": "bad"}])
def test_invalid_bnb_metadata_keeps_conservative_fallback(tmp_path, state):
    checkpoint(tmp_path, state=state)
    _, adapter = storage.tensor_sizes(tmp_path, 16)
    assert adapter == 16 * (15728640 + 1) * 4


def test_quant_metadata_reads_are_bounded_and_weight_payload_is_not_read(tmp_path, monkeypatch):
    checkpoint(tmp_path)
    original = Path.open
    reads = []

    class Reader:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.stream.close()

        def read(self, size=-1):
            assert 0 <= size <= 65536
            reads.append((self.stream.tell(), size))
            return self.stream.read(size)

        def seek(self, *args):
            return self.stream.seek(*args)

    monkeypatch.setattr(Path, "open", lambda self, mode="r", *a, **kw: Reader(original(self, mode, *a, **kw)) if mode == "rb" else original(self, mode, *a, **kw))
    assert storage.tensor_sizes(tmp_path, 16)[1] == 720896
    assert any(offset > 15_000_000 for offset, _ in reads)
    assert sum(size for _, size in reads) < 10000
