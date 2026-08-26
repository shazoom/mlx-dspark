"""Publish non-mutating logical memory snapshots from generation-owned caches."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import Any


@dataclass(frozen=True, slots=True)
class CacheMemory:
    """Logical array bytes owned by target, drafter, and recurrent rung caches."""

    target_bytes: int | None
    drafter_bytes: int | None
    rung_bytes: int | None = 0

    @property
    def total_bytes(self) -> int | None:
        """Return the exclusive total, or ``None`` when any component is unknown."""
        values = (self.target_bytes, self.drafter_bytes, self.rung_bytes)
        return None if None in values else sum(values)  # type: ignore[arg-type]


def array_tree_bytes(value: object, seen: set[int] | None = None) -> int | None:
    """Count existing array leaves by ``nbytes`` without evaluating or synchronizing them."""
    seen = seen if seen is not None else set()
    if value is None:
        return 0
    if isinstance(value, dict):
        return _sum_known(array_tree_bytes(item, seen) for item in value.values())
    if isinstance(value, (list, tuple)):
        return _sum_known(array_tree_bytes(item, seen) for item in value)
    size = getattr(value, "nbytes", None)
    if type(size) is not int or size < 0:
        return None
    identity = id(value)
    if identity in seen:
        return 0
    seen.add(identity)
    return size


def cache_memory(target_cache: object, drafter_context: object) -> CacheMemory:
    """Measure supported target-cache and drafter-context layouts as exclusive bytes."""
    seen: set[int] = set()
    target = _target_cache_bytes(target_cache, seen)
    drafter = _drafter_context_bytes(drafter_context, seen)
    return CacheMemory(target, drafter)


class MemorySnapshotStore:
    """Hold the latest coherent generation-thread cache observation for HTTP readers."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._active = CacheMemory(0, 0)
        self._retained = CacheMemory(0, 0)

    def publish(self, active: CacheMemory, retained: CacheMemory) -> None:
        """Atomically replace both active and retained observations."""
        with self._lock:
            self._active = active
            self._retained = retained

    def payload(self, machine: dict[str, Any]) -> dict[str, Any]:
        """Return the versioned public attribution object without touching MLX arrays."""
        with self._lock:
            active, retained = self._active, self._retained
        target = _weight_bytes(machine.get("target"))
        drafter = _weight_bytes(machine.get("drafter"))
        overlap = bool((machine.get("drafter") or {}).get(
            "may_include_bound_target_tensors", False))
        return {
            "schema_version": 1,
            "sample_boundary": "generation_thread",
            "target_model_bytes": target,
            "draft_model_bytes": drafter,
            "draft_model_may_overlap_target": overlap,
            "active_context_bytes": active.total_bytes,
            "active_target_cache_bytes": active.target_bytes,
            "active_drafter_cache_bytes": active.drafter_bytes,
            "retained_cache_bytes": retained.total_bytes,
            "retained_target_cache_bytes": retained.target_bytes,
            "retained_drafter_cache_bytes": retained.drafter_bytes,
            "retained_rung_bytes": retained.rung_bytes,
            "cache_components_exclusive": True,
        }


def _target_cache_bytes(cache: object, seen: set[int]) -> int | None:
    if cache is None:
        return 0
    if not isinstance(cache, (list, tuple)):
        return None
    values = []
    for layer in cache:
        if hasattr(layer, "keys") and hasattr(layer, "values"):
            values.append(array_tree_bytes((layer.keys, layer.values), seen))
        elif hasattr(layer, "state"):
            values.append(array_tree_bytes(layer.state, seen))
        else:
            values.append(None)
    return _sum_known(values)


def _drafter_context_bytes(context: object, seen: set[int]) -> int | None:
    if context is None:
        return 0
    if isinstance(context, (list, tuple)):
        return _sum_known(_drafter_context_bytes(item, seen) for item in context)
    if hasattr(context, "k") and hasattr(context, "v"):
        return array_tree_bytes((context.k, context.v), seen)
    return None


def _sum_known(values) -> int | None:
    total = 0
    for value in values:
        if value is None:
            return None
        total += value
    return total


def _weight_bytes(value: object) -> int | None:
    if not isinstance(value, dict):
        return None
    total = value.get("total_bytes")
    return total if type(total) is int and total >= 0 else None
