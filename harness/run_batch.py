"""Frozen evaluation harness - the rules of the world. Do NOT modify
during evolution. Runs N seeded 4-player games with the EvolvingPlayer
rotating through every seat (cancels first-player advantage), and
reports win rate with a Wilson 95% interval.

Usage: python3 harness/run_batch.py --games 400 --seed-start 100000 \
         --opponent weighted --out reports/baseline.json
"""
import argparse
import json
import math
import os
import sys
import time

# Python randomizes string hashing per process, which changes catanatron games
# for the same seed. Re-exec with a fixed hash seed so seeds are reproducible.
if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from catanatron import Game, RandomPlayer
from catanatron.models.player import Color
from catanatron.players.weighted_random import WeightedRandomPlayer
from catanatron.players.search import VictoryPointPlayer
from catanatron.state_functions import player_key

from players.evolving_player import EvolvingPlayer, VERSION

OPPONENTS = {"random": RandomPlayer, "weighted": WeightedRandomPlayer,
             "vp": VictoryPointPlayer, "self": EvolvingPlayer}
COLORS = [Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE]


def wilson(w, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = w / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(center - half, 4), round(center + half, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--seed-start", type=int, default=100000)
    ap.add_argument("--opponent", default="weighted", choices=list(OPPONENTS))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    opp_cls = OPPONENTS[args.opponent]
    wins = 0
    vp_total = 0
    t0 = time.time()
    for i in range(args.games):
        seat = i % 4
        evo_color = COLORS[seat]
        players = [EvolvingPlayer(c) if j == seat else opp_cls(c)
                   for j, c in enumerate(COLORS)]
        game = Game(players, seed=args.seed_start + i)
        winner = game.play()
        if winner == evo_color:
            wins += 1
        key = player_key(game.state, evo_color)
        vp_total += game.state.player_state[f"{key}_ACTUAL_VICTORY_POINTS"]

    lo, hi = wilson(wins, args.games)
    result = {
        "player_version": VERSION,
        "opponent": args.opponent,
        "games": args.games,
        "seed_start": args.seed_start,
        "seed_end": args.seed_start + args.games - 1,
        "wins": wins,
        "win_rate": round(wins / args.games, 4),
        "wilson_95": [lo, hi],
        "avg_victory_points": round(vp_total / args.games, 2),
        "wall_seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(result, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
