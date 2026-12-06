import contextlib
import copy
from types import SimpleNamespace

import pytest

from songe.backends import Interrupted
from songe.sleep.evaluate import ReferenceCache, references
from tests.test_learning import Tokenizer


def scenes(count):
    return [{"id": str(i), "conversation": "anchor-" + str(i), "split": "anchor",
             "context": [{"role": "user", "content": "Question " + str(i)}],
             "teacher_answer": {"content": "A training target, not a base reference"}}
            for i in range(count)]


def backend(config, batch):
    model = SimpleNamespace(tokenizer=Tokenizer(), config=config, check=lambda: None,
                            rollouts=batch, original=False)

    @contextlib.contextmanager
    def base():
        model.original = True
        try:
            yield
        finally:
            model.original = False

    model.base = base
    return model


def test_cold_references_use_bounded_base_batches_with_independent_fixed_seeds(config):
    calls = []

    def batch(steps, seeds):
        assert model.original
        calls.append((steps, seeds))
        assert all(s["teacher_answer"] is None for s in steps)
        return [[int(s["id"]) + 1] for s in steps]

    model = backend(config, batch)
    model.sample = lambda *a, **k: pytest.fail("Every row was answered in its base batch")
    steps = scenes(8)
    original = copy.deepcopy(steps)
    got = references(model, steps)
    assert len(calls) == 2 and all(len(s) == 4 and seeds == [7613] * 4 for s, seeds in calls)
    assert [r["y"] for r in got] == [[i + 1] for i in range(8)]
    assert steps == original
    assert model.original is False


def test_cached_rows_are_not_resampled_and_batch_fallback_samples_only_missing_rows(config, tmp_path):
    calls, singles = [], []

    def batch(steps, seeds):
        calls.append([s["id"] for s in steps])
        return [[12], None, [14]]

    model = backend(config, batch)
    model.sample = lambda prompt, seed: (singles.append(seed) or [13], "", None)
    cache = ReferenceCache(tmp_path / "refs", "original-base")
    steps = scenes(4)
    # One reference exists already; it never enters the new batch.
    single = backend(config, lambda *a: pytest.fail("One row uses sample"))
    single.sample = lambda *a, **k: ([11], "", None)
    references(single, steps[:1], cache=cache)
    first = references(model, steps, cache=cache)
    again = references(model, steps, cache=cache)
    assert calls == [["1", "2", "3"]] and singles == [7613]
    assert [r["y"] for r in first] == [[11], [12], [13], [14]]
    # The same answers; only those sampled in that check are marked so (#361).
    assert [r["sampled_now"] for r in first] == [False, True, True, True]
    assert not any(r.pop("sampled_now") for r in again)
    assert again == [{k: v for k, v in r.items() if k != "sampled_now"} for r in first]


def test_a_user_return_during_a_reference_batch_stops_instead_of_falling_back(config):
    def stop(*args):
        raise Interrupted("User returned")

    model = backend(config, stop)
    model.sample = lambda *a, **k: pytest.fail("A stop must propagate")
    with pytest.raises(Interrupted, match="User returned"):
        references(model, scenes(4))
