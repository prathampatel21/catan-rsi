"""Fast 1v1 dev check of a checkpoint vs a built-in bot (not a gate, not sealed).

  PYTHONHASHSEED=0 python -m policy.quick_eval --policy checkpoints/v1.pt --opponent value \
      --games 400 --seed-start 5900000

Use policy/eval_runner.py for gated and sealed evaluations.
"""
import argparse
import json
import math
import os
from multiprocessing import Pool

if os.environ.get("PYTHONHASHSEED") != "0":
    raise RuntimeError("start Python with PYTHONHASHSEED=0")

import torch  # noqa: E402
from catanatron import Game, RandomPlayer  # noqa: E402
from catanatron.models.player import Color  # noqa: E402
from catanatron.players.minimax import AlphaBetaPlayer  # noqa: E402
from catanatron.players.value import ValueFunctionPlayer  # noqa: E402
from catanatron.players.weighted_random import WeightedRandomPlayer  # noqa: E402

from policy import player as P  # noqa: E402

BOTS = {"random": RandomPlayer, "weighted": WeightedRandomPlayer,
        "value": ValueFunctionPlayer, "alphabeta": AlphaBetaPlayer}
_NET = None


def _init(path):
    global _NET
    torch.set_num_threads(1)
    _NET = P.load_policy_checkpoint(path)


def one(job):
    seed, opp = job
    winner = Game([P.PolicyPlayer(Color.RED, _NET), BOTS[opp](Color.BLUE)], seed=seed).play()
    return winner == Color.RED


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 4), round(c + h, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--opponent", default="value", choices=BOTS)
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--seed-start", type=int, required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    jobs = [(a.seed_start + i, a.opponent) for i in range(a.games)]
    with Pool(a.workers, initializer=_init, initargs=(a.policy,)) as pool:
        wins = sum(pool.map(one, jobs, chunksize=4))
    print(json.dumps({"policy": a.policy, "opponent": a.opponent, "games": a.games, "wins": wins,
                      "win_rate": wins / a.games, "wilson95": wilson(wins, a.games),
                      "seed_range": [a.seed_start, a.seed_start + a.games - 1]}, indent=2))


if __name__ == "__main__":
    main()
