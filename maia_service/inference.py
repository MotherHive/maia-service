"""Maia 3 policy and value inference owned by the public service.

Maia 3 is a Chessformer transformer shipped as the `maia3` package, NOT an lc0
weights file. We load the checkpoint once (cached in memory) and run a single
forward pass per position, then softmax over the legal moves to get the full
human-move distribution p(move) conditioned on player Elo.

Heavy deps (torch, maia3) are imported lazily inside the functions so the rest
of the app — and the metric unit tests — import without them installed.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections import OrderedDict, deque
from functools import lru_cache

from maia_service.cache import get_disk_cache
from maia_service.config import settings
from maia_service.singleflight import SingleFlight
from maia_service import profiling

logger = logging.getLogger(__name__)


def _fen_key(fen: str) -> str:
    """Canonical position key: the FEN minus its halfmove + fullmove counters.

    Maia's tokenization uses only piece placement + side-to-move, and the legal-
    move mask adds castling rights + en-passant square -- all in the first four
    FEN fields. The trailing move counters never affect the output, so dropping
    them collapses transposition-equivalent positions onto one cache entry.
    """
    return fen.rsplit(" ", 2)[0]

# The cached Maia engine carries mutable state (board, history, Elo) that
# move_probabilities sets then reads, so concurrent requests must not interleave
# on it. Engine loading also needs a lock: functools.lru_cache is thread-safe for
# cache state, but it does not coalesce concurrent misses for the same key.
_engine_lock = threading.Lock()
_infer_lock = threading.Lock()
_prob_cache_lock = threading.Lock()
_PROB_CACHE_MAXSIZE = 8192
_prob_cache: OrderedDict[tuple[str, int, str, str], dict[str, float]] = OrderedDict()
# Coalesce concurrent misses so two threads never run the same forward pass; the
# second waits on the first's result. Keyed by the policy cache key.
_prob_flight: SingleFlight[tuple[str, int, str, str], dict[str, float]] = SingleFlight()

# Value-head (WDL) cache. Keyed by (fen_key, self_elo, oppo_elo, variant, device);
# unlike the policy cache it carries oppo_elo because the value prediction is
# conditioned on both players' ratings.
_value_cache_lock = threading.Lock()
_VALUE_CACHE_MAXSIZE = 8192
_value_cache: OrderedDict[tuple[str, int, int, str, str], tuple[float, int]] = (
    OrderedDict()
)
_value_flight: SingleFlight[tuple[str, int, int, str, str], tuple[float, int]] = (
    SingleFlight()
)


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
    fen: str, rating: int | None = None, variant: str | None = None
) -> dict[str, float]:
    """Return {uci_move: probability} over legal moves for a human at `rating`.

    Probabilities sum to ~1 across the legal moves (softmax over the policy head,
    masked to legal moves). Memoized by (fen, rating, variant) so the
    practical-eval tree and repeat requests don't re-run the model.
    """
    return move_probabilities_many([fen], rating, variant).get(fen, {})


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
    Different Elos mix fine in one batch (per-row elo tensors); different
    variants/devices are split out since they are different models.
    """
    import torch
    from torch.amp import autocast

    batch_size = max(1, settings.maia_batch_size)
    while True:
        batch = [_infer_queue.get()]
        deadline = time.monotonic() + _BATCH_WINDOW_S
        while len(batch) < batch_size:
            remaining = deadline - time.monotonic()
            try:
                if remaining <= 0:
                    batch.append(_infer_queue.get_nowait())
                else:
                    batch.append(_infer_queue.get(timeout=remaining))
            except queue.Empty:
                break

        groups: dict[tuple[str, str], list[_InferRequest]] = {}
        for request in batch:
            groups.setdefault((request.variant, request.device), []).append(request)
        for (variant, device), requests in groups.items():
            try:
                eng = _engine(variant, device)
                tokens = torch.stack([r.tokens for r in requests]).to(eng.cfg.device)
                self_elos = torch.tensor(
                    [r.elo for r in requests], dtype=torch.long, device=eng.cfg.device
                )
                oppo_elos = torch.tensor(
                    [r.oppo_elo for r in requests],
                    dtype=torch.long,
                    device=eng.cfg.device,
                )
                with _infer_lock:
                    with torch.inference_mode(), autocast(
                        "cuda",
                        enabled=eng.cfg.use_amp and str(eng.cfg.device).startswith("cuda"),
                    ):
                        logits_move, logits_value, _ = eng.model(tokens, self_elos, oppo_elos)
                    logits_move = logits_move.float().cpu()
                    logits_value = logits_value.float().cpu()
                for row, request in enumerate(requests):
                    request.logits = logits_move[row]
                    request.value_logits = logits_value[row]
            except BaseException as exc:  # propagate to callers; never strand a waiter
                for request in requests:
                    request.error = exc
            finally:
                for request in requests:
                    request.event.set()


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


def move_probabilities_many(
    fens: list[str],
    rating: int | None = None,
    variant: str | None = None,
    board_by_fen: dict[str, "object"] | None = None,
) -> dict[str, dict[str, float]]:
    """Return Maia move distributions for many FENs using batched inference.

    The result is keyed by FEN. Cached entries are returned without touching the
    model; uncached positions are grouped into tensor batches so GPU inference is
    fed with useful work instead of many single-position forwards.

    ``board_by_fen`` lets a caller that already parsed these FENs (e.g. the policy
    blender) hand the boards in, so misses are not re-parsed from string here.
    """
    import chess
    import torch
    from maia3.dataset import get_legal_moves_mask

    variant = variant or settings.maia_variant
    elo = rating or settings.maia_elo
    device_setting = settings.maia_device
    unique = list(dict.fromkeys(fens))
    out: dict[str, dict[str, float]] = {}
    disk = get_disk_cache("maia.db", "probs")

    # The device is deliberately NOT part of the disk key. It is a placement
    # choice, not a semantic one: the same checkpoint at the same Elo answers a
    # position the same way wherever it runs, so keying on it forked the store
    # into per-device copies that could never hit each other. Worse, "auto" and
    # the device it resolves to are the same run under two names, so flipping
    # the setting orphaned every row already on disk.
    def disk_key(fen: str) -> str:
        return f"{variant}:{elo}:{_fen_key(fen)}"

    with _prob_cache_lock:
        misses = []
        for fen in unique:
            key = (_fen_key(fen), elo, variant, device_setting)
            cached = _prob_cache.get(key)
            if cached is None:
                misses.append(fen)
            else:
                _prob_cache.move_to_end(key)
                out[fen] = cached

    # Pull surviving misses from disk before running the model on them. Maia in
    # eval mode is deterministic, so a stored distribution is exactly what the
    # forward pass would reproduce.
    if misses and disk is not None:
        found = disk.get_many([disk_key(fen) for fen in misses])
        still: list[str] = []
        for fen in misses:
            raw = found.get(disk_key(fen))
            if raw is not None:
                dist = json.loads(raw)
                key = (_fen_key(fen), elo, variant, device_setting)
                with _prob_cache_lock:
                    _prob_cache[key] = dist
                    _prob_cache.move_to_end(key)
                    if len(_prob_cache) > _PROB_CACHE_MAXSIZE:
                        _prob_cache.popitem(last=False)
                out[fen] = dist
            else:
                still.append(fen)
        misses = still

    if not misses:
        return out

    # Single-flight in front of the batcher: collapse the surviving misses onto
    # their canonical policy key (transposition-equivalent FENs share one forward
    # pass) and let at most one thread compute each key. A concurrent caller that
    # misses the same key waits on this thread's result instead of enqueuing a
    # duplicate forward pass -- the batcher only coalesces *different* positions.
    def prob_key(fen: str) -> tuple[str, int, str, str]:
        return (_fen_key(fen), elo, variant, device_setting)

    fens_by_key: dict[tuple[str, int, str, str], list[str]] = {}
    for fen in misses:
        fens_by_key.setdefault(prob_key(fen), []).append(fen)

    claimed_keys, waiters = _prob_flight.begin(fens_by_key.keys())

    # A claimed key may have been filled by another thread between the disk miss
    # and the claim; serve those from cache and only compute what is still absent.
    # `compute_fens` carries one representative FEN per key still needing the model.
    results: dict[tuple[str, int, str, str], dict[str, float]] = {}
    compute_fens: list[str] = []
    with _prob_cache_lock:
        for key in claimed_keys:
            cached = _prob_cache.get(key)
            if cached is not None:
                results[key] = cached
                for fen in fens_by_key[key]:
                    out[fen] = cached
            else:
                compute_fens.append(fens_by_key[key][0])

    error: BaseException | None = None
    try:
        if compute_fens:
            eng = _engine(variant, device_setting)
            _ensure_batcher()

            # One span over every forward pass for these misses: model inference plus
            # the per-move CPU post-processing. This is the Maia cost the profiler reports.
            supplied = board_by_fen or {}
            with profiling.span("maia.infer", items=len(compute_fens)):
                boards = [supplied.get(fen) or chess.Board(fen) for fen in compute_fens]
                fresh = {
                    fen: {}
                    for fen, board in zip(compute_fens, boards)
                    if board.is_game_over()
                }
                active = [
                    (fen, board)
                    for fen, board in zip(compute_fens, boards)
                    if not board.is_game_over()
                ]
                # Tokenize on the caller thread (parallel across requests), hand the
                # forward pass to the batcher, then mask + softmax back on this thread so
                # only the model itself is shared. The batcher caps its own batch sizes.
                requests = [
                    _InferRequest(
                        _history_for_board(board, eng.cfg), elo, variant, device_setting
                    )
                    for _fen, board in active
                ]
                for request in requests:
                    _infer_queue.put(request)
                for request in requests:
                    request.event.wait()
                    if request.error is not None:
                        raise request.error

                if requests:
                    # Mask + softmax the whole batch once on CPU. Doing this per row on the
                    # GPU forced a host<->device sync for every legal move (`float(probs[idx])`),
                    # which dominated runtime; here there are zero per-move syncs.
                    masks = torch.stack([
                        get_legal_moves_mask(board, eng.all_moves_dict)
                        for _fen, board in active
                    ])
                    logits = torch.stack([request.logits for request in requests])
                    probs = torch.softmax(logits.masked_fill(~masks, float("-inf")), dim=-1)

                    for row, (fen, board) in enumerate(active):
                        legal_set = set(board.legal_moves)
                        row_probs = probs[row].tolist()
                        dist: dict[str, float] = {}
                        for idx in masks[row].nonzero().flatten().tolist():
                            move = _move_from_index_for_board(eng, board, idx, legal_set)
                            if move is not None:
                                dist[move.uci()] = row_probs[idx]
                        fresh[fen] = dist

                with _prob_cache_lock:
                    for fen, dist in fresh.items():
                        key = prob_key(fen)
                        _prob_cache[key] = dist
                        _prob_cache.move_to_end(key)
                        if len(_prob_cache) > _PROB_CACHE_MAXSIZE:
                            _prob_cache.popitem(last=False)
                        results[key] = dist
                        for sibling in fens_by_key[key]:
                            out[sibling] = dist

                if disk is not None:
                    disk.set_many(
                        [(disk_key(fen), json.dumps(dist)) for fen, dist in fresh.items()]
                    )
    except BaseException as exc:  # never strand a waiting thread
        error = exc
    finally:
        if error is None:
            _prob_flight.publish(claimed_keys, results)
        else:
            _prob_flight.fail(claimed_keys, error)
    if error is not None:
        raise error

    def prob_fallback(key: tuple[str, int, str, str]) -> dict[str, float]:
        with _prob_cache_lock:
            return _prob_cache.get(key, {})

    for key, dist in _prob_flight.wait(waiters, prob_fallback).items():
        for fen in fens_by_key[key]:
            out[fen] = dist

    return out


def value_evals_many(
    items: list[tuple[str, int, int]],
    variant: str | None = None,
    board_by_fen: dict[str, "object"] | None = None,
) -> dict[str, tuple[float, int]]:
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
    """
    import chess
    import torch

    variant = variant or settings.maia_variant
    device_setting = settings.maia_device

    # One fen has a fixed side-to-move, hence fixed (self, oppo) within a request;
    # keep the first pairing seen and de-dupe on fen.
    by_fen: dict[str, tuple[int, int]] = {}
    for fen, self_elo, oppo_elo in items:
        by_fen.setdefault(fen, (self_elo, oppo_elo))

    out: dict[str, tuple[float, int]] = {}
    disk = get_disk_cache("maia.db", "values")

    def cache_key(fen: str) -> tuple[str, int, int, str, str]:
        self_elo, oppo_elo = by_fen[fen]
        return (_fen_key(fen), self_elo, oppo_elo, variant, device_setting)

    # Device excluded from the disk key for the same reason as the policy cache
    # above: it is placement, not meaning.
    def disk_key(fen: str) -> str:
        self_elo, oppo_elo = by_fen[fen]
        return f"{variant}:{self_elo}:{oppo_elo}:{_fen_key(fen)}"

    with _value_cache_lock:
        misses = []
        for fen in by_fen:
            cached = _value_cache.get(cache_key(fen))
            if cached is None:
                misses.append(fen)
            else:
                _value_cache.move_to_end(cache_key(fen))
                out[fen] = cached

    def remember(fen: str, val: tuple[float, int]) -> None:
        key = cache_key(fen)
        with _value_cache_lock:
            _value_cache[key] = val
            _value_cache.move_to_end(key)
            if len(_value_cache) > _VALUE_CACHE_MAXSIZE:
                _value_cache.popitem(last=False)
        out[fen] = val

    if misses and disk is not None:
        found = disk.get_many([disk_key(fen) for fen in misses])
        still: list[str] = []
        for fen in misses:
            raw = found.get(disk_key(fen))
            if raw is not None:
                score, cp = json.loads(raw)
                remember(fen, (float(score), int(cp)))
            else:
                still.append(fen)
        misses = still

    if not misses:
        return out

    # Single-flight: one thread computes each value key; concurrent callers for the
    # same (position, self_elo, oppo_elo) wait on its result. FENs sharing a cache
    # key collapse onto one forward pass (`compute_fens` holds one per key).
    fens_by_key: dict[tuple[str, int, int, str, str], list[str]] = {}
    for fen in misses:
        fens_by_key.setdefault(cache_key(fen), []).append(fen)

    claimed_keys, waiters = _value_flight.begin(fens_by_key.keys())

    results: dict[tuple[str, int, int, str, str], tuple[float, int]] = {}
    compute_fens: list[str] = []
    with _value_cache_lock:
        for key in claimed_keys:
            cached = _value_cache.get(key)
            if cached is not None:
                results[key] = cached
                for fen in fens_by_key[key]:
                    out[fen] = cached
            else:
                compute_fens.append(fens_by_key[key][0])

    error: BaseException | None = None
    try:
        if compute_fens:
            eng = _engine(variant, device_setting)
            _ensure_batcher()

            supplied = board_by_fen or {}
            with profiling.span("maia.value", items=len(compute_fens)):
                active = [
                    (fen, supplied.get(fen) or chess.Board(fen)) for fen in compute_fens
                ]
                requests = [
                    _InferRequest(
                        _history_for_board(board, eng.cfg),
                        by_fen[fen][0],
                        variant,
                        device_setting,
                        oppo_elo=by_fen[fen][1],
                    )
                    for fen, board in active
                ]
                for request in requests:
                    _infer_queue.put(request)

                fresh: dict[str, tuple[float, int]] = {}
                for (fen, board), request in zip(active, requests):
                    request.event.wait()
                    if request.error is not None:
                        raise request.error
                    loss, draw, win = torch.softmax(request.value_logits, dim=-1).tolist()
                    stm_score = win + 0.5 * draw
                    stm_cp = round((win - loss) * 1000)
                    if board.turn == chess.WHITE:
                        fresh[fen] = (stm_score, int(stm_cp))
                    else:
                        fresh[fen] = (1.0 - stm_score, int(-stm_cp))

                for fen, val in fresh.items():
                    key = cache_key(fen)
                    remember(fen, val)
                    results[key] = val
                    for sibling in fens_by_key[key]:
                        out[sibling] = val
                if disk is not None:
                    disk.set_many(
                        [(disk_key(fen), json.dumps(val)) for fen, val in fresh.items()]
                    )
    except BaseException as exc:  # never strand a waiting thread
        error = exc
    finally:
        if error is None:
            _value_flight.publish(claimed_keys, results)
        else:
            _value_flight.fail(claimed_keys, error)
    if error is not None:
        raise error

    def value_fallback(key: tuple[str, int, int, str, str]) -> tuple[float, int]:
        with _value_cache_lock:
            return _value_cache[key]

    for key, val in _value_flight.wait(waiters, value_fallback).items():
        for fen in fens_by_key[key]:
            out[fen] = val

    return out
