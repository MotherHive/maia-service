"""Maia 3 policy and value inference owned by the public service.

Maia 3 is a Chessformer transformer shipped as the `maia3` package, NOT an lc0
weights file. We load the checkpoint once (cached in memory) and run a single
forward pass per position, then softmax over the legal moves to get the full
human-move distribution p(move) conditioned on player Elo.

Heavy deps (torch, maia3) are imported lazily inside the functions so the rest
of the app — and the metric unit tests — import without them installed.

Layout, outermost first: the public entry points (`move_probabilities_many`,
`value_evals_many`, `policy_and_value_many`) do cache bookkeeping only; `_Memo`
holds the RAM+disk memo shared by both heads; the `_InferRequest` batcher owns
the model; and the small `_policy_pass` / `_white_pov_value` helpers turn raw
logits into the values the callers want.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections import OrderedDict, deque
from contextlib import contextmanager
from functools import lru_cache
from typing import Callable, Generic, Iterable, Iterator, TypeVar

from maia_service.cache import get_disk_cache
from maia_service.config import settings
from maia_service.singleflight import SingleFlight
from maia_service import profiling

logger = logging.getLogger(__name__)

V = TypeVar("V")

# Both caches key on (fen_key, self_elo, oppo_elo, variant, device). Maia
# conditions on the pair of ratings, and it does so for the policy head as well
# as the value head, so neither may be keyed on the mover's rating alone.
_CacheKey = tuple[str, int, int, str, str, str]


def _fen_key(fen: str) -> str:
    """Canonical position key: the FEN minus its halfmove + fullmove counters.

    Maia's tokenization uses only piece placement + side-to-move, and the legal-
    move mask adds castling rights + en-passant square -- all in the first four
    FEN fields. The trailing move counters never affect the output, so dropping
    them collapses transposition-equivalent positions onto one cache entry.
    """
    return fen.rsplit(" ", 2)[0]


def _cache_key(
    fen: str, self_elo: int, oppo_elo: int, variant: str, device: str
) -> _CacheKey:
    """RAM cache key for one position under one conditioning."""
    return (
        _fen_key(fen),
        self_elo,
        oppo_elo,
        variant,
        device,
        settings.maia_source_revision,
    )


def _disk_key(fen: str, self_elo: int, oppo_elo: int, variant: str) -> str:
    """Disk cache key for one position under one conditioning.

    The device is deliberately NOT part of the key. It is a placement choice, not
    a semantic one: the same checkpoint at the same Elo answers a position the
    same way wherever it runs, so keying on it forked the store into per-device
    copies that could never hit each other. Worse, "auto" and the device it
    resolves to are the same run under two names, so flipping the setting
    orphaned every row already on disk.

    Both Elos are in the key. The output is conditioned on the pair, so a row
    keyed on the mover's rating alone would be served to a request naming a
    different opponent as though it had answered that question too. Rows written
    before the opponent joined the key are unreachable under this format and
    simply age out; do not try to migrate them, since there is no way to know
    what opponent rating they were computed against.
    """
    legacy = f"{variant}:{self_elo}:{oppo_elo}:{_fen_key(fen)}"
    revision = settings.maia_source_revision.strip()
    # Preserve the existing development cache. Published deployments name an
    # immutable source revision, which prevents a changed checkpoint under the
    # same variant label from inheriting stale rows.
    return legacy if not revision or revision == "development" else f"{revision}:{legacy}"


# Bumped when the stored value payload changes shape. v2 added the draw mass.
#
# Only the value store is versioned. Rows written before the bump hold a real
# forward pass but no draw, and there is no way to recover one from a score --
# they would otherwise be served forever, leaving sharpness permanently
# unavailable for exactly the positions a user has already looked at. Bumping
# makes them unreachable instead of deleting them: no destructive migration on
# a cache someone may have spent hours filling, and the rows age out.
#
# The policy store is deliberately NOT versioned. Move distributions are
# unchanged by this, and they are the expensive half.
_VALUE_FORMAT = "v2"


def _value_disk_key(fen: str, self_elo: int, oppo_elo: int, variant: str) -> str:
    """Disk cache key for a value row, namespaced by payload format."""
    return f"{_VALUE_FORMAT}:{_disk_key(fen, self_elo, oppo_elo, variant)}"


def _conditioning(
    variant: str | None, rating: int | None, oppo_rating: int | None
) -> tuple[str, int, int]:
    """Fill in the configured defaults: ``(variant, self_elo, oppo_elo)``.

    An unset opponent falls back to the mover's own rating -- a player facing
    their own strength -- which is what a caller that does not know who the
    opponent is should want.
    """
    return (
        variant or settings.maia_variant,
        rating or settings.maia_elo,
        oppo_rating if oppo_rating is not None else (rating or settings.maia_elo),
    )


class _LruCache(Generic[V]):
    """Thread-safe, size-bounded ``{_CacheKey: value}`` store with LRU eviction."""

    def __init__(self, maxsize: int) -> None:
        self._lock = threading.Lock()
        self._maxsize = maxsize
        self._data: OrderedDict[_CacheKey, V] = OrderedDict()

    def get_many(self, keys: Iterable[_CacheKey]) -> dict[_CacheKey, V]:
        """Return the subset of ``keys`` present, marking each hit most-recent."""
        found: dict[_CacheKey, V] = {}
        with self._lock:
            for key in keys:
                value = self._data.get(key)
                if value is not None:
                    self._data.move_to_end(key)
                    found[key] = value
        return found

    def get(self, key: _CacheKey) -> V | None:
        return self.get_many([key]).get(key)

    def put_many(self, items: Iterable[tuple[_CacheKey, V]]) -> None:
        """Insert values, evicting the oldest entries once over the size bound."""
        with self._lock:
            for key, value in items:
                self._data[key] = value
                self._data.move_to_end(key)
                if len(self._data) > self._maxsize:
                    self._data.popitem(last=False)


# The cached Maia engine carries mutable state (board, history, Elo) that the
# forward pass sets then reads, so concurrent requests must not interleave on it.
# Engine loading also needs a lock: functools.lru_cache is thread-safe for cache
# state, but it does not coalesce concurrent misses for the same key.
_engine_lock = threading.Lock()
_infer_lock = threading.Lock()

_CACHE_MAXSIZE = 8192
_prob_cache: _LruCache[dict[str, float]] = _LruCache(_CACHE_MAXSIZE)
_value_cache: _LruCache[tuple[float, int, float | None]] = _LruCache(_CACHE_MAXSIZE)

# Coalesce concurrent misses so two threads never run the same forward pass; the
# second waits on the first's result. Keyed by the relevant cache key.
_prob_flight: SingleFlight[_CacheKey, dict[str, float]] = SingleFlight()
_value_flight: SingleFlight[_CacheKey, tuple[float, int, float]] = SingleFlight()


def _white_pov_value(value_logits, board) -> tuple[float, int, float]:
    """WDL logits -> White-POV ``(score, cp, draw)``.

    The value head emits ``[loss, draw, win]`` from the side-to-move's
    perspective. ``score`` is expected game score in ``[0, 1]``
    (``win + draw/2``); ``cp`` is the win-loss margin in permille (maia3's
    ``cp_from_wdl`` convention). Both flip when Black is to move.

    ``draw`` is carried alongside because ``score`` and ``cp`` do not span the
    head's output: ``win + draw + loss == 1`` and ``score == win + draw/2``
    together give ``cp/1000 == win - loss == 2*score - 1``, so ``cp`` is a
    restatement of ``score`` and the pair is one equation in three unknowns.
    Draw mass is the missing coordinate, and the only one that separates "either
    player might win" from "nobody is winning this" -- the two look identical at
    ``score == 0.5``. It needs no flip: both players draw the same game.

    One copy, because both heads' callers need it: the value path asks for it
    directly, and the policy path gets the same logits free from its own
    forward pass.
    """
    import chess
    import torch

    loss, draw, win = torch.softmax(value_logits, dim=-1).tolist()
    stm_score = win + 0.5 * draw
    stm_cp = round((win - loss) * 1000)
    if board.turn == chess.WHITE:
        return (stm_score, int(stm_cp), float(draw))
    return (1.0 - stm_score, int(-stm_cp), float(draw))


# --------------------------------------------------------------------------- #
# RAM + disk memo
# --------------------------------------------------------------------------- #


class _Memo(Generic[V]):
    """The RAM + disk memo covering one request's keyspace.

    Both heads cache the same way -- a bounded LRU in front of a disk store -- and
    differ only in how a FEN maps to its keys and how a value is serialised. The
    key functions are supplied by the caller because the Elo pair they close over
    is per-request for the policy head and per-FEN for the value head.
    """

    def __init__(
        self,
        ram: _LruCache[V],
        disk,
        *,
        cache_key: Callable[[str], _CacheKey],
        disk_key: Callable[[str], str],
        decode: Callable[[str], V],
        encode: Callable[[V], str],
        max_disk_entries: int,
    ) -> None:
        self._ram = ram
        self._disk = disk
        self.cache_key = cache_key
        self._disk_key = disk_key
        self._decode = decode
        self._encode = encode
        self._max_disk_entries = max(0, max_disk_entries)

    def take_cached(self, fens: list[str], out: dict[str, V]) -> list[str]:
        """Move RAM hits for ``fens`` into ``out``; return the FENs that missed."""
        keyed = [(fen, self.cache_key(fen)) for fen in fens]
        hits = self._ram.get_many(key for _fen, key in keyed)
        misses: list[str] = []
        for fen, key in keyed:
            value = hits.get(key)
            if value is None:
                misses.append(fen)
            else:
                out[fen] = value
        return misses

    def take_from_disk(self, fens: list[str], out: dict[str, V]) -> list[str]:
        """Move disk hits into ``out`` and RAM; return the FENs that missed.

        Worth doing before running the model on them: Maia in eval mode is
        deterministic, so a stored row is exactly what the forward pass would
        reproduce.
        """
        if not fens or self._disk is None:
            return fens
        found = self._disk.get_many([self._disk_key(fen) for fen in fens])
        misses: list[str] = []
        for fen in fens:
            raw = found.get(self._disk_key(fen))
            if raw is None:
                misses.append(fen)
                continue
            value = self._decode(raw)
            self._ram.put_many([(self.cache_key(fen), value)])
            out[fen] = value
        return misses

    def save(self, fresh: dict[str, V]) -> None:
        """File freshly computed values in RAM and, if configured, on disk."""
        if not fresh:
            return
        self._ram.put_many(
            (self.cache_key(fen), value) for fen, value in fresh.items()
        )
        if self._disk is not None:
            self._disk.set_many(
                [
                    (self._disk_key(fen), self._encode(value))
                    for fen, value in fresh.items()
                ]
            )
            if self._max_disk_entries:
                self._disk.trim(self._max_disk_entries)

    def split_claimed(
        self,
        claimed_keys: list[_CacheKey],
        fens_by_key: dict[_CacheKey, list[str]],
        out: dict[str, V],
    ) -> tuple[dict[_CacheKey, V], list[str]]:
        """Serve claims that are already cached; return ``(results, compute_fens)``.

        A claimed key may have been filled by another thread between this thread's
        disk miss and its claim. Those are answered from cache here; the returned
        ``compute_fens`` carries one representative FEN per key still needing the
        model, and ``results`` is the partial map to hand back to single-flight.
        """
        results: dict[_CacheKey, V] = {}
        compute_fens: list[str] = []
        cached = self._ram.get_many(claimed_keys)
        for key in claimed_keys:
            value = cached.get(key)
            if value is None:
                compute_fens.append(fens_by_key[key][0])
            else:
                results[key] = value
                _spread(out, fens_by_key, key, value)
        return results, compute_fens


def _policy_memo(
    variant: str, elo: int, oppo_elo: int, device: str
) -> _Memo[dict[str, float]]:
    return _Memo(
        _prob_cache,
        get_disk_cache("maia.db", "probs"),
        cache_key=lambda fen: _cache_key(fen, elo, oppo_elo, variant, device),
        disk_key=lambda fen: _disk_key(fen, elo, oppo_elo, variant),
        decode=json.loads,
        encode=json.dumps,
        max_disk_entries=settings.policy_disk_cache_entries,
    )


def _value_memo(
    variant: str, elos: Callable[[str], tuple[int, int]], device: str
) -> _Memo[tuple[float, int, float]]:
    """Value memo whose keys read a per-FEN ``(self_elo, oppo_elo)`` from ``elos``."""
    return _Memo(
        _value_cache,
        get_disk_cache("maia.db", "values"),
        cache_key=lambda fen: _cache_key(fen, *elos(fen), variant, device),
        disk_key=lambda fen: _value_disk_key(fen, *elos(fen), variant),
        decode=_decode_value,
        encode=json.dumps,
        max_disk_entries=settings.value_disk_cache_entries,
    )


def _decode_value(raw: str) -> tuple[float, int, float | None]:
    """Decode a cached value, tolerating entries written before draw was stored.

    Rows are namespaced by ``_VALUE_FORMAT``, so a two-element payload should no
    longer be reachable from disk -- but the RAM cache and any in-flight caller
    can still hold one across a reload, and it costs nothing to read it. Such an
    entry keeps its score (a real forward pass produced it) and reports ``None``
    for draw rather than a reconstruction: a score alone fixes only
    ``win - loss``, so every draw mass consistent with it is admissible and the
    widest puts one of win/loss at exactly zero. Callers that need the draw
    treat ``None`` as "not measured" and say nothing.
    """
    decoded = json.loads(raw)
    if len(decoded) == 2:
        score, cp = decoded
        return (float(score), int(cp), None)
    score, cp, draw = decoded
    return (float(score), int(cp), None if draw is None else float(draw))


def _group_by_cache_key(
    fens: list[str], cache_key: Callable[[str], _CacheKey]
) -> dict[_CacheKey, list[str]]:
    """Collapse FENs onto their cache key -- transposition-equivalent ones share one."""
    grouped: dict[_CacheKey, list[str]] = {}
    for fen in fens:
        grouped.setdefault(cache_key(fen), []).append(fen)
    return grouped


def _spread(
    out: dict[str, V],
    fens_by_key: dict[_CacheKey, list[str]],
    key: _CacheKey,
    value: V,
) -> None:
    """Give every FEN that collapsed onto ``key`` the same result."""
    for fen in fens_by_key[key]:
        out[fen] = value


def _record(
    memo: _Memo[V],
    fresh: dict[str, V],
    fens_by_key: dict[_CacheKey, list[str]],
    results: dict[_CacheKey, V],
    out: dict[str, V],
) -> None:
    """Cache fresh values and hand them to this request and to any waiters."""
    memo.save(fresh)
    for fen, value in fresh.items():
        key = memo.cache_key(fen)
        results[key] = value
        _spread(out, fens_by_key, key, value)


@contextmanager
def _publishing(
    flight: SingleFlight[_CacheKey, V],
    claimed_keys: list[_CacheKey],
    results: dict[_CacheKey, V],
) -> Iterator[None]:
    """Release every claimed key on the way out -- never strand a waiting thread.

    ``results`` is read at exit, so the body may keep filling it in place.
    """
    try:
        yield
    except BaseException as exc:
        flight.fail(claimed_keys, exc)
        raise
    flight.publish(claimed_keys, results)


def _prob_fallback(key: _CacheKey) -> dict[str, float]:
    """Cache read for a waiter whose producer published via the cache alone."""
    cached = _prob_cache.get(key)
    return {} if cached is None else cached


def _value_fallback(key: _CacheKey) -> tuple[float, int, float]:
    cached = _value_cache.get(key)
    if cached is None:
        raise KeyError(key)
    return cached


# --------------------------------------------------------------------------- #
# Model loading + batched forward passes
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=4)
def _cached_engine(variant: str, device: str):
    """Load + cache a Maia3 engine (one model held in memory per variant/device)."""
    import torch
    from maia3.uci import Maia3UCIEngine, parse_args

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = parse_args(["--model", variant, "--device", device])
    eng = Maia3UCIEngine(cfg)
    eng.ensure_model_loaded()  # resolves + downloads the checkpoint from HF on first call
    if getattr(eng, "model", None) is not None:
        eng.model.eval()
    logger.info("Maia3 using device: %s", device)
    return eng


def _engine(variant: str, device: str):
    """Return a cached Maia3 engine, loading at most one engine at a time."""
    with _engine_lock:
        return _cached_engine(variant, device)


class _InferRequest:
    """One position's forward-pass request, handed to the batcher thread."""

    __slots__ = (
        "tokens", "elo", "oppo_elo", "variant", "device", "event",
        "logits", "value_logits", "error",
    )

    def __init__(
        self,
        tokens,
        elo: int,
        variant: str,
        device: str,
        oppo_elo: int | None = None,
    ):
        self.tokens = tokens
        self.elo = elo
        # Policy callers leave oppo unset (Maia policy conditions on the player's
        # own elo, opponent == self); value callers pass the real opponent rating.
        self.oppo_elo = oppo_elo if oppo_elo is not None else elo
        self.variant = variant
        self.device = device
        self.event = threading.Event()
        self.logits = None
        self.value_logits = None
        self.error: BaseException | None = None


_infer_queue: "queue.Queue[_InferRequest]" = queue.Queue()
_batcher_started = threading.Event()
# How long the batcher waits for stragglers after the first request arrives.
# Concurrent single-position callers (the per-ply subtree walks) land within a
# couple of ms of each other; a longer window only adds latency for solo calls.
_BATCH_WINDOW_S = 0.002


def _ensure_batcher() -> None:
    with _engine_lock:
        if not _batcher_started.is_set():
            threading.Thread(
                target=_batcher_loop, daemon=True, name="maia-batcher"
            ).start()
            _batcher_started.set()


def _batcher_loop() -> None:
    """Collect concurrent inference requests into one forward pass.

    Without this, N worker threads asking for one position each run N serialized
    single-row forwards (the model lock admits one at a time). The batcher
    gathers whatever arrives within the window -- across requests and threads --
    and runs a single batched forward, which costs about the same as one row.
    """
    batch_size = max(1, settings.maia_batch_size)
    while True:
        batch = _collect_batch(batch_size)
        for (variant, device), requests in _group_by_model(batch).items():
            _serve_group(variant, device, requests)


def _collect_batch(max_size: int) -> list[_InferRequest]:
    """Block for one request, then sweep up whatever arrives inside the window."""
    batch = [_infer_queue.get()]
    deadline = time.monotonic() + _BATCH_WINDOW_S
    while len(batch) < max_size:
        remaining = deadline - time.monotonic()
        try:
            if remaining <= 0:
                batch.append(_infer_queue.get_nowait())
            else:
                batch.append(_infer_queue.get(timeout=remaining))
        except queue.Empty:
            break
    return batch


def _group_by_model(
    batch: list[_InferRequest],
) -> dict[tuple[str, str], list[_InferRequest]]:
    """Split a batch per model. Different Elos mix fine in one pass (per-row elo
    tensors); different variants/devices do not, being different models."""
    groups: dict[tuple[str, str], list[_InferRequest]] = {}
    for request in batch:
        groups.setdefault((request.variant, request.device), []).append(request)
    return groups


def _serve_group(variant: str, device: str, requests: list[_InferRequest]) -> None:
    """Answer one model's requests, releasing their waiters whatever happens."""
    try:
        eng = _engine(variant, device)
        logits_move, logits_value = _forward(eng, requests)
        for row, request in enumerate(requests):
            request.logits = logits_move[row]
            request.value_logits = logits_value[row]
    except BaseException as exc:  # propagate to callers; never strand a waiter
        for request in requests:
            request.error = exc
    finally:
        for request in requests:
            request.event.set()


def _forward(eng, requests: list[_InferRequest]):
    """Run one batched forward pass; returns CPU ``(move_logits, value_logits)``."""
    import torch
    from torch.amp import autocast

    device = eng.cfg.device
    tokens = torch.stack([r.tokens for r in requests]).to(device)
    self_elos = torch.tensor([r.elo for r in requests], dtype=torch.long, device=device)
    oppo_elos = torch.tensor(
        [r.oppo_elo for r in requests], dtype=torch.long, device=device
    )
    with _infer_lock:
        with torch.inference_mode(), autocast(
            "cuda", enabled=eng.cfg.use_amp and str(device).startswith("cuda")
        ):
            logits_move, logits_value, _ = eng.model(tokens, self_elos, oppo_elos)
        return logits_move.float().cpu(), logits_value.float().cpu()


def _history_for_board(board, cfg):
    from maia3.dataset import get_historical_tokens, tokenize_board

    history = deque([tokenize_board(board)], maxlen=cfg.history)
    return get_historical_tokens(
        history,
        cfg,
        base=0.0,
        inc=0.0,
        clk_left_before=0.0,
        clk_ponder=0.0,
    )


def _build_requests(
    eng,
    active: list[tuple[str, "object"]],
    elos: Callable[[str], tuple[int, int]],
    variant: str,
    device: str,
) -> list[_InferRequest]:
    """One request per ``(fen, board)``; ``elos(fen)`` gives its ``(self, oppo)`` pair.

    Tokenization happens here, on the calling thread (so it runs in parallel
    across requests); only the forward pass itself is handed to the batcher.
    """
    requests = []
    for fen, board in active:
        self_elo, oppo_elo = elos(fen)
        requests.append(
            _InferRequest(
                _history_for_board(board, eng.cfg),
                self_elo,
                variant,
                device,
                oppo_elo=oppo_elo,
            )
        )
    return requests


def _run_batched(requests: list[_InferRequest]) -> None:
    """Enqueue requests and block until every one has its logits, or raise."""
    for request in requests:
        _infer_queue.put(request)
    for request in requests:
        request.event.wait()
        if request.error is not None:
            raise request.error


def _move_from_index_for_board(eng, board, idx: int, legal_set):
    import chess
    from maia3.utils import mirror_move

    move_uci = eng.idx_to_move[int(idx)]
    # Maia predicts from side-to-move perspective; black positions are mirrored
    # before tokenization and must be mirrored back to board coordinates.
    if board.turn == chess.BLACK:
        move_uci = mirror_move(move_uci)

    try:
        move = chess.Move.from_uci(move_uci)
    except ValueError:
        return None
    # O(1) membership against a prebuilt set; `board.legal_moves` regenerates the
    # full move list on every `in`, which is O(L^2) across a position's legal moves.
    if move not in legal_set:
        return None
    return move


def _policy_distributions(
    eng, active: list[tuple[str, "object"]], requests: list[_InferRequest]
) -> dict[str, dict[str, float]]:
    """Mask + softmax the batch's move logits into ``{fen: {uci: prob}}``.

    Done once for the whole batch on CPU. Doing this per row on the GPU forced a
    host<->device sync for every legal move (``float(probs[idx])``), which
    dominated runtime; here there are zero per-move syncs.
    """
    import torch
    from maia3.dataset import get_legal_moves_mask

    masks = torch.stack(
        [get_legal_moves_mask(board, eng.all_moves_dict) for _fen, board in active]
    )
    logits = torch.stack([request.logits for request in requests])
    probs = torch.softmax(logits.masked_fill(~masks, float("-inf")), dim=-1)

    dists: dict[str, dict[str, float]] = {}
    for row, (fen, board) in enumerate(active):
        legal_set = set(board.legal_moves)
        row_probs = probs[row].tolist()
        dist: dict[str, float] = {}
        for idx in masks[row].nonzero().flatten().tolist():
            move = _move_from_index_for_board(eng, board, idx, legal_set)
            if move is not None:
                dist[move.uci()] = row_probs[idx]
        dists[fen] = dist
    return dists


def _policy_pass(
    eng,
    fens: list[str],
    board_for: Callable[[str], "object"],
    elo: int,
    oppo_elo: int,
    variant: str,
    device: str,
) -> tuple[dict[str, dict[str, float]], dict[str, tuple[float, int, float]]]:
    """Forward pass for uncached positions -> ``(distributions, white_pov_values)``.

    The value head comes back on the same pass, at no extra cost, so it is
    returned rather than discarded. Game-over boards short-circuit to an empty
    distribution and are held out of the pass entirely, which is why they are
    absent from the values too: the value head is undefined once the game is
    decided.
    """
    boards = [(fen, board_for(fen)) for fen in fens]
    dists: dict[str, dict[str, float]] = {
        fen: {} for fen, board in boards if board.is_game_over()
    }
    active = [(fen, board) for fen, board in boards if not board.is_game_over()]
    if not active:
        return dists, {}

    requests = _build_requests(eng, active, lambda _fen: (elo, oppo_elo), variant, device)
    _run_batched(requests)
    dists.update(_policy_distributions(eng, active, requests))
    values = {
        fen: _white_pov_value(request.value_logits, board)
        for (fen, board), request in zip(active, requests)
    }
    return dists, values


# --------------------------------------------------------------------------- #
# Public entry points
# --------------------------------------------------------------------------- #


def warmup() -> None:
    """Load the checkpoint + run one forward pass before serving requests.

    The model (and its CUDA context) is otherwise loaded lazily on the first
    analysis, adding seconds to that request. Called from app startup; the single
    forward also triggers CUDA kernel init so the first real batch is fast.
    """
    variant = settings.maia_variant
    _engine(variant, settings.maia_device)  # checkpoint -> device (CUDA context)
    move_probabilities_many(
        ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"],
        settings.maia_elo,
        variant,
    )


def move_probabilities(
    fen: str,
    rating: int | None = None,
    variant: str | None = None,
    oppo_rating: int | None = None,
) -> dict[str, float]:
    """Return {uci_move: probability} over legal moves for a human at `rating`.

    Probabilities sum to ~1 across the legal moves (softmax over the policy head,
    masked to legal moves). Memoized by (fen, rating, variant) so the
    practical-eval tree and repeat requests don't re-run the model.
    """
    return move_probabilities_many(
        [fen], rating, variant, oppo_rating=oppo_rating
    ).get(fen, {})


def move_probabilities_many(
    fens: list[str],
    rating: int | None = None,
    variant: str | None = None,
    board_by_fen: dict[str, "object"] | None = None,
    oppo_rating: int | None = None,
) -> dict[str, dict[str, float]]:
    """Return Maia move distributions for many FENs using batched inference.

    The result is keyed by FEN. Cached entries are returned without touching the
    model; uncached positions are grouped into tensor batches so GPU inference is
    fed with useful work instead of many single-position forwards.

    ``board_by_fen`` lets a caller that already parsed these FENs (e.g. the policy
    blender) hand the boards in, so misses are not re-parsed from string here.

    ``oppo_rating`` conditions the model on a real opponent; see
    :func:`_conditioning` for what an unset one means.

    Every forward pass run here also produces the value head, at no extra cost.
    Rather than discard it, the White-POV eval is written into the value cache on
    the way past, so a later ``value_evals_many`` for the same
    ``(position, rating, oppo_rating)`` is a cache lookup instead of a second
    pass over a position the model has already seen.
    """
    import chess

    variant, elo, oppo_elo = _conditioning(variant, rating, oppo_rating)
    device = settings.maia_device
    memo = _policy_memo(variant, elo, oppo_elo, device)

    out: dict[str, dict[str, float]] = {}
    misses = memo.take_cached(list(dict.fromkeys(fens)), out)
    misses = memo.take_from_disk(misses, out)
    if not misses:
        return out

    # Single-flight in front of the batcher: collapse the surviving misses onto
    # their canonical policy key and let at most one thread compute each. A
    # concurrent caller that misses the same key waits on this thread's result
    # instead of enqueuing a duplicate forward pass -- the batcher only coalesces
    # *different* positions.
    fens_by_key = _group_by_cache_key(misses, memo.cache_key)
    claimed_keys, waiters = _prob_flight.begin(fens_by_key.keys())
    results, compute_fens = memo.split_claimed(claimed_keys, fens_by_key, out)

    with _publishing(_prob_flight, claimed_keys, results):
        if compute_fens:
            eng = _engine(variant, device)
            _ensure_batcher()
            supplied = board_by_fen or {}

            # One span over every forward pass for these misses: model inference plus
            # the per-move CPU post-processing. This is the Maia cost the profiler reports.
            with profiling.span("maia.infer", items=len(compute_fens)):
                dists, values = _policy_pass(
                    eng,
                    compute_fens,
                    lambda fen: supplied.get(fen) or chess.Board(fen),
                    elo,
                    oppo_elo,
                    variant,
                    device,
                )
                _record(memo, dists, fens_by_key, results, out)
                # Siblings share `_fen_key` and therefore share the value key too,
                # so the representative's free eval covers all of them.
                _value_memo(variant, lambda _fen: (elo, oppo_elo), device).save(values)

    for key, dist in _prob_flight.wait(waiters, _prob_fallback).items():
        _spread(out, fens_by_key, key, dist)

    return out


def policy_and_value_many(
    fens: list[str],
    rating: int | None = None,
    variant: str | None = None,
    board_by_fen: dict[str, "object"] | None = None,
    oppo_rating: int | None = None,
) -> tuple[dict[str, dict[str, float]], dict[str, tuple[float, int, float]]]:
    """Both heads for many positions, keyed by FEN: ``(policies, values)``.

    One forward pass answers both. ``move_probabilities_many`` files the value it
    got for free into the value cache, so the ``value_evals_many`` call below is
    a cache sweep for everything the model just ran, and only pays for positions
    the policy pass did not cover -- ones served from a policy cache entry older
    than this arrangement, which fills itself in on first use.

    Game-over positions come back from the policy pass with an empty
    distribution and are held out of the value request: the value head is
    undefined once the game is decided, and it is the caller's job to supply the
    verdict for those.
    """
    policies = move_probabilities_many(
        fens, rating, variant, board_by_fen, oppo_rating
    )
    _variant, elo, oppo_elo = _conditioning(variant, rating, oppo_rating)
    items = [(fen, elo, oppo_elo) for fen, dist in policies.items() if dist]
    values = value_evals_many(items, variant, board_by_fen) if items else {}
    return policies, values


def value_evals_many(
    items: list[tuple[str, int, int]],
    variant: str | None = None,
    board_by_fen: dict[str, "object"] | None = None,
) -> dict[str, tuple[float, int, float]]:
    """Maia value-head evals for many positions, keyed by FEN.

    Each item is ``(fen, self_elo, oppo_elo)``. ``board_by_fen`` lets the scorer,
    which already parsed every position, pass the boards in so misses are not
    re-parsed here. The value head emits WDL logits
    ``[loss, draw, win]`` from the side-to-move's perspective, conditioned on both
    ratings. The result is in WHITE POV: ``score`` is expected game score in
    ``[0, 1]`` (``win + draw/2``) and ``cp`` is the win-loss margin in permille
    (maia3's ``cp_from_wdl`` convention), both flipped when Black is to move.

    Terminal positions must be filtered by the caller -- the value head is
    undefined once the game is over. Memoized in RAM + on disk like the policy
    distribution, since the forward pass is deterministic in eval mode.

    Positions the policy path has already run come back from the RAM cache
    without a forward pass: ``move_probabilities_many`` files the value its own
    pass produced.
    """
    import chess

    variant = variant or settings.maia_variant
    device = settings.maia_device

    # One fen has a fixed side-to-move, hence fixed (self, oppo) within a request;
    # keep the first pairing seen and de-dupe on fen.
    elos_by_fen: dict[str, tuple[int, int]] = {}
    for fen, self_elo, oppo_elo in items:
        elos_by_fen.setdefault(fen, (self_elo, oppo_elo))

    memo = _value_memo(variant, elos_by_fen.__getitem__, device)

    out: dict[str, tuple[float, int, float]] = {}
    misses = memo.take_cached(list(elos_by_fen), out)
    misses = memo.take_from_disk(misses, out)
    if not misses:
        return out

    # Single-flight: one thread computes each value key; concurrent callers for the
    # same (position, self_elo, oppo_elo) wait on its result. FENs sharing a cache
    # key collapse onto one forward pass (`compute_fens` holds one per key).
    fens_by_key = _group_by_cache_key(misses, memo.cache_key)
    claimed_keys, waiters = _value_flight.begin(fens_by_key.keys())
    results, compute_fens = memo.split_claimed(claimed_keys, fens_by_key, out)

    with _publishing(_value_flight, claimed_keys, results):
        if compute_fens:
            eng = _engine(variant, device)
            _ensure_batcher()
            supplied = board_by_fen or {}

            with profiling.span("maia.value", items=len(compute_fens)):
                active = [
                    (fen, supplied.get(fen) or chess.Board(fen)) for fen in compute_fens
                ]
                requests = _build_requests(
                    eng, active, elos_by_fen.__getitem__, variant, device
                )
                _run_batched(requests)
                fresh = {
                    fen: _white_pov_value(request.value_logits, board)
                    for (fen, board), request in zip(active, requests)
                }
                _record(memo, fresh, fens_by_key, results, out)

    for key, val in _value_flight.wait(waiters, _value_fallback).items():
        _spread(out, fens_by_key, key, val)

    return out
