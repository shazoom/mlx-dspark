"""Model-free contracts for dependency-owned logical memory attribution."""

from __future__ import annotations

import queue

import pytest

from mlx_dspark import batch_engine as batch_module
from mlx_dspark import server as S
from mlx_dspark.batch_engine import SpecSlots
from mlx_dspark.generate import GenResult
from mlx_dspark.memory_snapshot import (
    CacheMemory,
    MemorySnapshotStore,
    array_tree_bytes,
    cache_memory,
)
from mlx_dspark.prefix_cache import PrefixCache


class _Array:
    def __init__(self, nbytes: int):
        self.nbytes = nbytes


class _TargetLayer:
    def __init__(self, *sizes: int):
        self.state = tuple(_Array(size) for size in sizes)
        self.offset = 0
        self.meta_state = None

    def trim(self, count: int) -> int:
        self.offset = max(0, self.offset - count)
        return count


class KVCache(_TargetLayer):
    """Test cache with the exact class name accepted by prefix-cache trim mode."""


class _RecurrentLayer(_TargetLayer):
    def is_trimmable(self) -> bool:
        return False


class _Ctx:
    def __init__(self, key_bytes: int, value_bytes: int):
        self.k = _Array(key_bytes)
        self.v = _Array(value_bytes)

    def trim_to(self, _length: int) -> None:
        pass


class _BatchLayer:
    def __init__(self, key_bytes: int, value_bytes: int):
        self.keys = _Array(key_bytes)
        self.values = _Array(value_bytes)


def test_array_tree_bytes_deduplicates_aliases_without_reading_values() -> None:
    shared = _Array(11)
    assert array_tree_bytes({"a": shared, "b": [shared, _Array(7)]}) == 18
    assert array_tree_bytes(object()) is None


def test_cache_memory_separates_target_and_drafter_arrays() -> None:
    measured = cache_memory([_TargetLayer(10, 20)], [_Ctx(3, 4)])
    assert measured == CacheMemory(target_bytes=30, drafter_bytes=7)
    assert measured.total_bytes == 37
    assert cache_memory([object()], None).total_bytes is None


def test_snapshot_payload_declares_boundary_and_overlap() -> None:
    store = MemorySnapshotStore()
    store.publish(CacheMemory(30, 7), CacheMemory(20, 5, 3))
    payload = store.payload({
        "target": {"total_bytes": 100},
        "drafter": {"total_bytes": 25, "may_include_bound_target_tensors": True},
    })
    assert payload["schema_version"] == 1
    assert payload["sample_boundary"] == "generation_thread"
    assert payload["active_context_bytes"] == 37
    assert payload["retained_cache_bytes"] == 28
    assert payload["draft_model_may_overlap_target"] is True
    assert payload["cache_components_exclusive"] is True


def test_drafter_weight_ownership_excludes_bound_target_arrays() -> None:
    shared = _Array(11)
    target_items = [("embed", shared), ("layer", _Array(20))]
    drafter_items = [("bound_embed", shared), ("head", _Array(7))]

    owned, excluded = S._exclusive_drafter_items(target_items, drafter_items)

    assert owned == [drafter_items[1]]
    assert excluded == 11


def test_prefix_snapshot_includes_trim_ctx_and_pending_rungs() -> None:
    prefix = PrefixCache(lambda: [_TargetLayer(10)], lambda: [_Ctx(3, 4)], min_reuse=1)
    cache, ctx, _ = prefix.acquire([1, 2, 3])
    cache[0].offset = 4
    prefix.store(cache, ctx, [1, 2, 3], [9, 10])
    assert prefix.memory_snapshot() == CacheMemory(10, 7, 0)
    assert prefix.shed("critical")["prefix_bytes_freed"] == 17

    checkpoint = PrefixCache(
        lambda: [_RecurrentLayer(13)], lambda: [_Ctx(5, 6)],
        min_reuse=1, checkpoint=True,
    )
    live_cache, live_ctx, _ = checkpoint.acquire([1, 2, 3])
    live_cache[0].state = (_Array(17),)
    checkpoint.rung(live_cache, 2)
    assert checkpoint.memory_snapshot() == CacheMemory(0, 0, 17)
    live_cache[0].state = (_Array(13),)
    checkpoint.checkpoint(live_cache, live_ctx, 3, [1, 2, 3])
    assert checkpoint.memory_snapshot() == CacheMemory(13, 11, 17)


def test_spec_slots_snapshot_counts_only_an_active_session() -> None:
    slots = SpecSlots.__new__(SpecSlots)
    slots.n_active = 2
    slots.caches = [_BatchLayer(100, 120)]
    slots.ctx = [[_Ctx(3, 4)], [_Ctx(5, 6)], None]
    assert slots.memory_snapshot() == CacheMemory(220, 18)
    slots.n_active = 0
    assert slots.memory_snapshot() == CacheMemory(0, 0)


class _Target:
    def make_cache(self):
        return [KVCache(30)]


class _Drafter:
    def make_ctx_cache(self):
        return [_Ctx(4, 5)]


def _engine(*, prefix_cache: bool = False) -> S.Engine:
    engine = S.Engine(
        _Target(), object(), _Drafter(), mode="dspark", model_id="model",
        target_repo="target", drafter_repo="draft", max_draft_tokens=2,
        prefix_cache=prefix_cache,
    )
    engine.machine = {
        "target": {"total_bytes": 100, "active_bytes": 100},
        "drafter": {"total_bytes": 25},
    }
    return engine


def _result() -> GenResult:
    return GenResult(
        text="x", token_ids=[1], num_tokens=1, num_rounds=1,
        accept_lengths=[1], target_forwards=1, seconds=0.1,
    )


def test_serial_generation_publishes_then_clears_active_cache(monkeypatch) -> None:
    engine = _engine()
    observed = []

    def generate(*_args, on_prefill, on_round, cache, ctx_caches, **_kwargs):
        on_prefill(cache, ctx_caches, 2)
        observed.append(engine.metrics()["memory_attribution"])
        on_round(drafted=1, accepted=1, committed=1, cap=1, source="draft")
        return _result()

    monkeypatch.setattr(S, "speculative_generate", generate)
    try:
        engine._generate_impl_inner([1, 2], 1, 0.0, 1.0, 0, [], None, None)
        assert observed[0]["active_context_bytes"] == 39
        assert engine.metrics()["memory_attribution"]["active_context_bytes"] == 0
    finally:
        engine.close()


def test_serial_failure_clears_active_observation(monkeypatch) -> None:
    engine = _engine()

    def fail(*_args, **_kwargs):
        raise RuntimeError("generation failed")

    monkeypatch.setattr(S, "speculative_generate", fail)
    try:
        with pytest.raises(RuntimeError, match="generation failed"):
            engine._generate_impl_inner([1], 1, 0.0, 1.0, 0, [], None, None)
        assert engine.metrics()["memory_attribution"]["active_context_bytes"] == 0
    finally:
        engine.close()


def test_serial_prefix_checkout_and_store_move_bytes_between_components(monkeypatch) -> None:
    engine = _engine(prefix_cache=True)
    during_request = []

    def generate(*_args, on_prefill, cache, ctx_caches, **_kwargs):
        on_prefill(cache, ctx_caches, 2)
        during_request.append(engine.metrics()["memory_attribution"])
        return _result()

    monkeypatch.setattr(S, "speculative_generate", generate)
    try:
        prompt = list(range(20))
        engine._generate_impl_inner(prompt, 1, 0.0, 1.0, 0, [], None, None)
        first_idle = engine.metrics()["memory_attribution"]
        engine._generate_impl_inner(prompt + [20], 1, 0.0, 1.0, 0, [], None, None)
        second_idle = engine.metrics()["memory_attribution"]
        assert during_request[0]["retained_cache_bytes"] == 0
        assert during_request[1]["active_context_bytes"] == 39
        assert during_request[1]["retained_cache_bytes"] == 0
        assert first_idle["retained_cache_bytes"] == 39
        assert second_idle["retained_cache_bytes"] == 39
    finally:
        engine.close()


def test_continuous_batch_session_publishes_and_clears_active_snapshot(monkeypatch) -> None:
    published = []

    class Engine:
        target = tokenizer = drafter = object()
        max_draft_tokens = 2
        cap_controller = None
        stats = {
            "requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
            "sum_accept_len": 0.0, "generation_seconds": 0.0, "decode_seconds": 0.0,
        }

        def _publish_memory(self, value):
            published.append(value)

    class Slots:
        def __init__(self, *_args, **_kwargs):
            self.n_active = 0
            self.meta = []

        @property
        def has_free_slot(self):
            return self.n_active < 2

        def admit(self, _ids, **kwargs):
            self.meta.append(kwargs["meta"])
            self.n_active += 1

        def memory_snapshot(self):
            return CacheMemory(self.n_active * 10, self.n_active * 2)

        def step(self):
            result = [(job, _result()) for job in self.meta]
            self.meta = []
            self.n_active = 0
            return result

    monkeypatch.setattr(batch_module, "SpecSlots", Slots)
    wrapper = S.BatchEngine.__new__(S.BatchEngine)
    wrapper.engine = Engine()
    wrapper.max_batch = 2
    wrapper._q = queue.Queue()
    wrapper.batch_stats = {
        "batched_requests": 0, "batches": 0, "max_batch_seen": 0,
        "serial_requests": 0,
    }
    jobs = [S._Job([1], {"max_tokens": 1, "stop": []}, None) for _ in range(2)]
    wrapper._run_session(jobs)
    assert jobs[0].done.is_set() and jobs[1].done.is_set()
    assert published[0] == CacheMemory(20, 4)
    assert published[-1] == CacheMemory(0, 0)
