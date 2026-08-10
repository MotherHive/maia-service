"""Per-request phase profiling to locate analysis chokepoints.

Off by default: `settings.profile = False` makes every `span(...)` a no-op, so
the hot path pays nothing. Enable with `PROFILE=1`. When on, `analyze_position`
opens a root profiler for the request and the four real cost centers record wall
time + item counts into it:

- ``maia.infer``       Maia forward passes (cache misses) + per-move post-processing
- ``stockfish.eval``   objective evals that missed both caches and hit an engine search
- ``stockfish.ranked`` root MultiPV searches that missed both caches
- ``lichess.fetch``    Opening Explorer HTTP fetches (when a token is configured)
- ``tree.walk``        the human-policy tree expansion (wraps the Maia spans above)

A summary is logged and attached to `AnalyzeResponse.profile`, so chokepoints are
visible from a single request: compare phase seconds + ms/item.

Why span the batch *wrappers* and not the inner workers: the heavy compute runs
in the `asyncio.to_thread` worker, and asyncio copies the context into that
thread, so the contextvar set in `analyze_position` is visible to the synchronous
batch calls it drives. The per-search / per-fetch work, by contrast, runs in
nested `ThreadPoolExecutor` workers that do *not* inherit the contextvar -- so a
span inside `_search`/`move_distribution` would be a silent no-op. The wrapper
blocks until its pool drains, so timing it captures the full parallel wall time,
which is exactly the granularity needed for "Maia vs Stockfish vs overhead".

Nested spans (``maia.infer`` inside ``tree.walk``) overlap by design; the wall
percentages can sum past 100. Read overhead as ``tree.walk - maia.infer``.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock


@dataclass
class _Phase:
    seconds: float = 0.0
    calls: int = 0
    items: int = 0


@dataclass
class Profiler:
    """Accumulates wall time + item counts per named phase for one request."""

    phases: dict[str, _Phase] = field(default_factory=dict)
    _lock: Lock = field(default_factory=Lock)
    _start: float = field(default_factory=time.perf_counter)

    def record(self, name: str, seconds: float, items: int) -> None:
        with self._lock:
            phase = self.phases.get(name)
            if phase is None:
                phase = self.phases[name] = _Phase()
            phase.seconds += seconds
            phase.calls += 1
            phase.items += items

    def summary(self) -> dict:
        """Phases sorted by total time, each with calls/items/ms-per-item/%wall."""
        with self._lock:
            wall = time.perf_counter() - self._start
            phases = {
                name: {
                    "seconds": round(phase.seconds, 4),
                    "calls": phase.calls,
                    "items": phase.items,
                    "ms_per_item": (
                        round(1000.0 * phase.seconds / phase.items, 2)
                        if phase.items
                        else None
                    ),
                    "pct_wall": round(100.0 * phase.seconds / wall, 1) if wall else None,
                }
                for name, phase in sorted(
                    self.phases.items(), key=lambda kv: kv[1].seconds, reverse=True
                )
            }
            return {"wall_seconds": round(wall, 4), "phases": phases}


_current: ContextVar[Profiler | None] = ContextVar("maia_service_profiler", default=None)


def start() -> Profiler:
    """Open a fresh profiler for the current context and make it active."""
    profiler = Profiler()
    _current.set(profiler)
    return profiler


def clear() -> None:
    """Detach the active profiler (subsequent spans are no-ops)."""
    _current.set(None)


def current() -> Profiler | None:
    return _current.get()


@contextmanager
def span(name: str, items: int = 0):
    """Time a block into the active profiler's `name` phase. No-op when off."""
    profiler = _current.get()
    if profiler is None:
        yield
        return
    started = time.perf_counter()
    try:
        yield
    finally:
        profiler.record(name, time.perf_counter() - started, items)


def format_summary(summary: dict) -> str:
    """One-line-per-phase text block for logging."""
    lines = [f"[profile] wall={summary['wall_seconds']:.3f}s"]
    for name, phase in summary["phases"].items():
        per_item = (
            f"{phase['ms_per_item']:.2f} ms/item" if phase["ms_per_item"] is not None else ""
        )
        lines.append(
            f"  {name:<16} {phase['seconds']:>8.3f}s "
            f"{(phase['pct_wall'] or 0.0):>5.1f}%  "
            f"calls={phase['calls']:<4} items={phase['items']:<6} {per_item}"
        )
    return "\n".join(lines)
