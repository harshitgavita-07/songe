"""Training on several GPUs: which ones, and the guard watching each."""

from types import SimpleNamespace

import pytest

from songe.memory import TrainingPlatform, chosen_gpus, gpus_needed, snapshot
from songe.platform import Accel, Memory

UUIDS = ["GPU-aaaa-1111", "GPU-bbbb-2222", "GPU-cccc-3333"]


def uuid_of(i):
    return UUIDS[i].removeprefix("GPU-")  # torch writes UUIDs without the prefix


def test_all_is_the_default_and_every_visible_gpu_in_order():
    assert chosen_gpus("all", 3, uuid_of) == [0, 1, 2]
    assert chosen_gpus(None, 2, uuid_of) == [0, 1]
    assert chosen_gpus("first", 3, uuid_of) == [0]


def weights(path, bf16_bytes, **config):
    """A model folder whose headers say it holds bf16_bytes of weights."""
    import json

    path.mkdir()
    header = json.dumps({"w": {"dtype": "BF16", "shape": [bf16_bytes // 2], "data_offsets": [0, 0]}})
    (path / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header.encode())
    (path / "config.json").write_text(json.dumps({"model_type": "llama", **config}))
    return str(path)


@pytest.mark.parametrize("size,used", [(900, 1), (1500, 2), (2500, 3), (9000, 3)])
def test_as_few_gpus_as_hold_the_model_in_bf16(tmp_path, size, used):
    model = weights(tmp_path / "m", size)
    assert gpus_needed(model, [1000, 1000, 1000]) == used
    assert gpus_needed(model, [1000, 1000, 1000], split="always") == 3


def test_models_that_cannot_be_split_yet_and_unknown_sizes_use_one(tmp_path):
    fp8 = weights(tmp_path / "fp8", 9000, quantization_config={"quant_method": "fp8"})
    packed = weights(tmp_path / "qfn", 9000, model_type="qwen4_exp")
    for model in (fp8, packed, "", str(tmp_path / "missing")):
        assert gpus_needed(model, [1000, 1000]) == 1


def test_positions_and_uuids_name_the_same_gpus():
    assert chosen_gpus([2, "0"], 3, uuid_of) == [2, 0]
    assert chosen_gpus(["GPU-bbbb-2222"], 3, uuid_of) == [1]
    assert chosen_gpus(["CCCC-3333", 2], 3, uuid_of) == [2]  # once, any spelling


@pytest.mark.parametrize("gpus", [[3], ["GPU-dddd"], []])
def test_a_gpu_that_is_not_there_is_refused(gpus):
    with pytest.raises(OSError):
        chosen_gpus(gpus, 3, uuid_of)


@pytest.fixture
def three_cards(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    devices = [Accel("cuda", "RTX 5090", 1000, 900 - 100 * i, UUIDS[i]) for i in range(3)]
    platform = SimpleNamespace(
        name="linux", accelerators=lambda: devices, memory=lambda: Memory(1000, 900)
    )
    return devices, platform


def test_a_model_that_fits_one_gpu_is_trained_and_watched_there(config, three_cards, tmp_path):
    devices, platform = three_cards
    config.model = weights(tmp_path / "small", 800)
    assert snapshot(TrainingPlatform(platform, config)).vram == (devices[0],)


def test_a_bigger_model_trains_on_and_watches_the_gpus_it_needs(config, three_cards, tmp_path):
    devices, platform = three_cards
    config.model = weights(tmp_path / "big", 1800)  # two GPUs' worth
    chosen = TrainingPlatform(platform, config)
    assert chosen.indices == [0, 1]
    assert snapshot(chosen).vram == tuple(devices[:2])
    config.torch_options = {"split": "always"}
    assert TrainingPlatform(platform, config).indices == [0, 1, 2]


def test_the_chosen_gpus_are_the_ones_watched(config, three_cards):
    devices, platform = three_cards
    config.torch_options = {"gpus": ["GPU-cccc-3333", 0], "split": "always"}
    chosen = TrainingPlatform(platform, config)
    assert chosen.indices == [2, 0]
    assert snapshot(chosen).vram == (devices[2], devices[0])
    devices.pop()  # a watched GPU's readings disappear: stop, never guess
    with pytest.raises(OSError, match="telemetry"):
        snapshot(chosen)


def test_an_explicit_device_is_still_one_gpu(config, three_cards):
    devices, platform = three_cards
    config.torch_options = {"device": "cuda:1"}
    assert snapshot(TrainingPlatform(platform, config)).vram == (devices[1],)


def test_positions_follow_the_visible_list(config, three_cards, monkeypatch):
    """With CUDA_VISIBLE_DEVICES torch numbers only the listed cards."""
    devices, platform = three_cards
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,GPU-aaaa")
    config.torch_options = {"split": "always"}
    chosen = TrainingPlatform(platform, config)
    assert chosen.indices == [2, 0]
    config.torch_options = {"gpus": [1]}
    assert TrainingPlatform(platform, config).indices == [0]


def test_select_devices_resolves_like_the_guard():
    from songe.backends.torch import TorchOptions, select_devices

    class Device(SimpleNamespace):
        pass

    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 3,
        get_device_properties=lambda i: SimpleNamespace(uuid=uuid_of(i)),
    )
    torch = SimpleNamespace(
        cuda=cuda,
        device=lambda kind, index=None: Device(type=kind, index=index),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    devices = select_devices(torch, TorchOptions(gpus=["GPU-cccc-3333", 0]))
    assert [(d.type, d.index) for d in devices] == [("cuda", 2), ("cuda", 0)]
    assert len(select_devices(torch, TorchOptions())) == 3  # allowed; the backend then uses as few as needed
    one = select_devices(torch, TorchOptions(device="cuda:1"))
    assert [d.type for d in one] == ["cuda:1"]  # passed through as asked


def test_the_panel_shows_every_gpu_and_the_ones_a_dream_trains_on(config, three_cards, tmp_path):
    from songe import capacity

    devices, platform = three_cards
    capacity._GPUS.update(at=0.0, value=None)
    config.model = weights(tmp_path / "small", 800)
    choice = capacity.gpu_choice(config, platform)
    assert [c["id"] for c in choice["cards"]] == UUIDS
    assert choice["chosen"] == "all" and choice["uses"] == [UUIDS[0]] and choice["fits"] is True
    config.model = weights(tmp_path / "big", 1800)
    config.torch_options = {"gpus": [UUIDS[2], UUIDS[1]]}
    capacity._GPUS.update(at=0.0, value=None)
    choice = capacity.gpu_choice(config, platform)
    assert choice["chosen"] == [UUIDS[2], UUIDS[1]] and choice["uses"] == [UUIDS[2], UUIDS[1]]
    config.torch_options = {"gpus": [UUIDS[0]]}  # 1800 on one 1000 card: 4-bit
    capacity._GPUS.update(at=0.0, value=None)
    assert capacity.gpu_choice(config, platform)["fits"] is False
    one = SimpleNamespace(name="linux", accelerators=lambda: devices[:1])
    capacity._GPUS.update(at=0.0, value=None)
    assert capacity.gpu_choice(config, one) is None  # one GPU: no chooser
    capacity._GPUS.update(at=0.0, value=None)
