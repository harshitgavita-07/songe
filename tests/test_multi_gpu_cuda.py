"""Layers split over two GPUs train as on one (needs two CUDA GPUs; skipped
elsewhere). Run on a rented machine: research/scripts/multigpu/."""

import pytest

from tests.crossplatform_helpers import tiny_model, torch_config

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="needs two CUDA GPUs",
)

STEP = {
    "context": [{"role": "user", "content": "Answer correct, then explain why it is right"}],
    "hindsight": [{"role": "user", "content": "wrong Answer: say it differently"}],
    "tools": [],
}


def open_backend(path, gpus):
    from songe.backends.torch import TorchBackend

    config = torch_config(path, device="auto")
    config.torch_options = {"gpus": gpus, "split": "always"}  # tiny: it would fit on one
    return TorchBackend(config)


@pytest.fixture(params=["llama", "qwen2"])
def pair(tmp_path, request):
    path = tiny_model(tmp_path / request.param, request.param)
    one = open_backend(path, [0])
    two = open_backend(path, [0, 1])
    # The same starting adapter on both (LoRA starts from each GPU's RNG).
    one.save(tmp_path / "start")
    two.restore(tmp_path / "start")
    with torch.no_grad():  # a non-zero adapter, so its gradients are compared too
        for (_, a), (_, b) in zip(
            sorted((n, p) for n, p in one.model.named_parameters() if p.requires_grad),
            sorted((n, p) for n, p in two.model.named_parameters() if p.requires_grad),
            strict=True,
        ):
            noise = torch.randn(a.shape, generator=torch.Generator().manual_seed(3)) * 0.02
            a.add_(noise.to(a.device, a.dtype))
            b.add_(noise.to(b.device, b.dtype))
    return one, two


def test_the_layers_are_on_both_gpus(pair):
    _, two = pair
    assert two.split
    placed = {p.device.index for p in two.model.parameters()}
    assert placed == {0, 1}
    assert two.head_device.index == 1  # output head on the last GPU


def test_split_training_matches_one_gpu(pair):
    one, two = pair
    y = one.sample(one_prompt(one), deterministic=True)[0]
    assert two.sample(one_prompt(two), deterministic=True)[0] == y
    loss_one, grads_one, _ = one.train_step(STEP, rollout=y)
    loss_two, grads_two, _ = two.train_step(STEP, rollout=y)
    assert loss_two == pytest.approx(loss_one, rel=2e-3, abs=1e-6)
    assert grads_one.keys() == grads_two.keys()
    for name, grad in grads_one.items():
        other = grads_two[name].float().cpu()
        assert torch.allclose(other, grad.float().cpu(), rtol=2e-2, atol=1e-5), name


def test_an_update_lands_on_every_gpu(pair):
    one, two = pair
    y = one.sample(one_prompt(one), deterministic=True)[0]
    for backend in (one, two):
        optimizer = backend.optimizer(1e-2)
        _, grads, _ = backend.train_step(STEP, rollout=y)
        assert backend.apply(grads, optimizer) > 0
    a = {n: p.detach().float().cpu() for n, p in one.model.named_parameters() if p.requires_grad}
    b = {n: p.detach().float().cpu() for n, p in two.model.named_parameters() if p.requires_grad}
    for name in a:
        assert torch.allclose(a[name], b[name], rtol=2e-2, atol=1e-4), name


def test_peak_memory_is_the_worst_gpu(pair):
    _, two = pair
    two.reset_peak_memory()
    y = two.sample(one_prompt(two), deterministic=True)[0]
    two.train_step(STEP, rollout=y)
    peaks = [torch.cuda.max_memory_allocated(d) for d in two.devices]
    assert min(peaks) > 0
    assert two.peak_memory() == max(peaks)


def one_prompt(backend):
    from songe.sleep.prompts import paired_prompts

    return paired_prompts(backend.tokenizer, STEP, backend.config)[0]
