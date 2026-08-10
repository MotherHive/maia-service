"""Single-flight coalescing for deterministic, cacheable engine work.

The engines memoize their output, but the cache is a check-then-act: two threads
that miss the *same* key at the same time both run the (expensive) computation and
both write the identical result. Batching (Maia) or the disk backfill (Lichess)
only narrows the window -- it does not close it.

``SingleFlight`` closes it. The first thread to miss a key *claims* it; any other
thread that misses the same key while it is in flight *waits* on the claimant's
result instead of recomputing. Because every cached computation here is
deterministic (Stockfish at a fixed depth, Maia in eval mode), the waiter's shared
result is byte-for-byte what it would have computed itself.

The primitive is transport-agnostic: it coalesces by opaque key and never touches
the caches themselves, so a caller keeps its existing RAM/disk cache logic and only
wraps the *miss* path. Typical use::

    claimed, waiters = flight.begin(missing_keys)
    results, error = {}, None
    try:
        # recompute only `claimed`; fill results[key] = value
        ...
    except BaseException as exc:            # never strand a waiter
        error = exc
    finally:
        if error is None:
            flight.publish(claimed, results)
        else:
            flight.fail(claimed, error)
    if error is not None:
        raise error
    resolved = flight.wait(waiters, fallback)  # {key: value} for the waited keys
"""

from __future__ import annotations

import threading
from typing import Callable, Generic, Hashable, Iterable, Mapping, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


class _Pending:
    """A single in-flight key: waiters block on ``event`` for ``value``/``error``."""

    __slots__ = ("event", "value", "error", "has_value")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.value: object = None
        self.error: BaseException | None = None
        self.has_value = False


class SingleFlight(Generic[K, V]):
    """Coalesce concurrent recomputation of the same key across threads.

    One instance guards one keyspace (e.g. Maia policy distributions). Safe to
    share across threads; every method is internally locked.
    """

    def __init__(self) -> None:
        self._pending: dict[K, _Pending] = {}
        self._lock = threading.Lock()

    def begin(self, keys: Iterable[K]) -> tuple[list[K], list[tuple[K, _Pending]]]:
        """Claim keys not already in flight; return ``(claimed, waiters)``.

        ``claimed`` is the caller's to compute -- it MUST later release every one
        via :meth:`publish` or :meth:`fail`, or a waiter blocks forever. ``waiters``
        is ``(key, pending)`` for keys another thread is already computing; resolve
        them with :meth:`wait`. Duplicate keys in the input are claimed once.
        """
        claimed: list[K] = []
        waiters: list[tuple[K, _Pending]] = []
        seen: set[K] = set()
        with self._lock:
            for key in keys:
                if key in seen:
                    continue
                seen.add(key)
                pend = self._pending.get(key)
                if pend is None:
                    self._pending[key] = _Pending()
                    claimed.append(key)
                else:
                    waiters.append((key, pend))
        return claimed, waiters

    def publish(self, keys: Iterable[K], results: Mapping[K, V]) -> None:
        """Release claimed ``keys``, handing waiters ``results[key]`` (or ``None``).

        A claimed key absent from ``results`` still releases its waiters (they fall
        back to their cache read via :meth:`wait`), so a partial result set never
        strands anyone.
        """
        with self._lock:
            for key in keys:
                pend = self._pending.pop(key, None)
                if pend is None:
                    continue
                if key in results:
                    pend.value = results[key]
                    pend.has_value = True
                pend.event.set()

    def fail(self, keys: Iterable[K], error: BaseException) -> None:
        """Release claimed ``keys`` with an error; waiters re-raise it."""
        with self._lock:
            for key in keys:
                pend = self._pending.pop(key, None)
                if pend is None:
                    continue
                pend.error = error
                pend.event.set()

    def wait(self, waiters: Iterable[tuple[K, _Pending]], fallback: Callable[[K], V]) -> dict[K, V]:
        """Block on each waiter; return ``{key: value}``.

        A producer that failed re-raises its error here. A producer that published
        no explicit value for a key (published via the cache alone) yields to
        ``fallback(key)``, which should read that key from the shared cache.
        """
        out: dict[K, V] = {}
        for key, pend in waiters:
            pend.event.wait()
            if pend.error is not None:
                raise pend.error
            out[key] = pend.value if pend.has_value else fallback(key)  # type: ignore[assignment]
        return out
