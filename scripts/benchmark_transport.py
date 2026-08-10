"""Compare direct Maia inference with this service's HTTP transport."""

from __future__ import annotations

import argparse
import random
import statistics
import time

import chess
import httpx

from maia_service import inference
from maia_service.config import settings


def generated_positions(count: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    board = chess.Board()
    positions: list[str] = []
    seen: set[str] = set()
    while len(positions) < count:
        if board.is_game_over() or board.ply() >= 90:
            board.reset()
        board.push(rng.choice(list(board.legal_moves)))
        if board.ply() < 4 or board.ply() % (3 + len(positions) % 5):
            continue
        fen = board.fen()
        if fen not in seen and not board.is_game_over():
            seen.add(fen)
            positions.append(fen)
    return positions


def timed(call):
    started = time.perf_counter()
    result = call()
    return result, (time.perf_counter() - started) * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8010")
    parser.add_argument("--token", default="")
    parser.add_argument("--variant", default=settings.maia_variant)
    parser.add_argument("--rating", type=int, default=settings.maia_elo)
    parser.add_argument("--opponent-rating", type=int, default=settings.maia_elo)
    parser.add_argument("--batch-sizes", default="1,16,64,256")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=time.time_ns() & 0xFFFFFFFF)
    args = parser.parse_args()

    sizes = [int(value) for value in args.batch_sizes.split(",") if value]
    if not sizes or any(size < 1 for size in sizes) or args.repetitions < 1:
        raise SystemExit("batch sizes and repetitions must be positive")

    settings.persist_cache = False
    positions = generated_positions(sum(sizes) * args.repetitions, args.seed)
    headers = {"Authorization": f"Bearer {args.token}"} if args.token else None
    offset = 0
    print(f"seed={args.seed} variant={args.variant} positions={len(positions)}")
    print("method  batch  direct_p50_ms  http_p50_ms  delta_ms  max_abs")

    with httpx.Client(
        base_url=args.url.rstrip("/"), timeout=180.0, headers=headers, trust_env=False
    ) as client:
        for size in sizes:
            policy_direct: list[float] = []
            policy_http: list[float] = []
            value_direct: list[float] = []
            value_http: list[float] = []
            policy_delta = 0.0
            value_delta = 0.0
            for _ in range(args.repetitions):
                fens = positions[offset : offset + size]
                offset += size

                direct_policy, elapsed = timed(
                    lambda: inference.move_probabilities_many(
                        fens, args.rating, args.variant
                    )
                )
                policy_direct.append(elapsed)
                policy_response, elapsed = timed(
                    lambda: client.post(
                        "/v1/policies",
                        json={
                            "variant": args.variant,
                            "positions": [
                                {"fen": fen, "rating": args.rating} for fen in fens
                            ],
                        },
                    ).raise_for_status().json()
                )
                policy_http.append(elapsed)
                remote_policy = {
                    row["fen"]: row["probabilities"]
                    for row in policy_response["positions"]
                }
                for fen, distribution in direct_policy.items():
                    if set(distribution) != set(remote_policy[fen]):
                        policy_delta = float("inf")
                        continue
                    policy_delta = max(
                        policy_delta,
                        *(abs(prob - remote_policy[fen][move]) for move, prob in distribution.items()),
                    )

                items = [
                    (fen, args.rating, args.opponent_rating) for fen in fens
                ]
                direct_value, elapsed = timed(
                    lambda: inference.value_evals_many(items, args.variant)
                )
                value_direct.append(elapsed)
                value_response, elapsed = timed(
                    lambda: client.post(
                        "/v1/values",
                        json={
                            "variant": args.variant,
                            "positions": [
                                {
                                    "fen": fen,
                                    "self_rating": args.rating,
                                    "opponent_rating": args.opponent_rating,
                                }
                                for fen in fens
                            ],
                        },
                    ).raise_for_status().json()
                )
                value_http.append(elapsed)
                remote_value = {
                    row["fen"]: (row["score"], row["cp"])
                    for row in value_response["positions"]
                }
                for fen, (score, cp) in direct_value.items():
                    other_score, other_cp = remote_value[fen]
                    value_delta = max(
                        value_delta, abs(score - other_score), abs(cp - other_cp)
                    )

            for name, direct, remote, delta in (
                ("policy", policy_direct, policy_http, policy_delta),
                ("value", value_direct, value_http, value_delta),
            ):
                direct_p50 = statistics.median(direct)
                remote_p50 = statistics.median(remote)
                print(
                    f"{name:<7} {size:>5} {direct_p50:>14.3f} "
                    f"{remote_p50:>12.3f} {remote_p50-direct_p50:>9.3f} "
                    f"{delta:>8.3g}"
                )


if __name__ == "__main__":
    main()
