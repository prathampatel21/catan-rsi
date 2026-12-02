"""Collect 1v1 teacher-labelled shards (one NPZ per game, matching policy/shard_contract.py).

Behaviour cloning:  the teacher plays and labels its own non-forced decisions.
DAgger (--policy):  the policy plays; the teacher labels every non-forced state the policy reached.

Reserve the seed range [seed-start, seed-start+games) in the shared ledger BEFORE running.

  PYTHONHASHSEED=0 python -m policy.collect --games 3000 --seed-start 5000000 --out data/bc
  PYTHONHASHSEED=0 python -m policy.collect --games 3000 --seed-start 5100000 --out data/dagger1 \
      --policy checkpoints/v1.pt
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

if os.environ.get("PYTHONHASHSEED") != "0":
    raise RuntimeError("start Python with PYTHONHASHSEED=0")

import torch  # noqa: E402
from catanatron import Game  # noqa: E402
from catanatron.models.player import Color  # noqa: E402
from catanatron.players.minimax import AlphaBetaPlayer  # noqa: E402
from catanatron.players.value import ValueFunctionPlayer  # noqa: E402
from catanatron.players.weighted_random import WeightedRandomPlayer  # noqa: E402

from policy import player as P  # noqa: E402

BOTS = {"value": ValueFunctionPlayer, "alphabeta": AlphaBetaPlayer, "weighted": WeightedRandomPlayer}
LEARNER, OPPONENT = Color.RED, Color.BLUE


class Recorder(P.Player):
    """Plays with `actor` (teacher or policy) and records the teacher's label."""

    def __init__(self, color, actor, teacher):
        super().__init__(color)
        self.actor, self.teacher, self.rows = actor, teacher, []

    def decide(self, game, actions):
        if len(actions) == 1:
            return actions[0]
        x, mask, _ = P.encode(game, self.color, actions)
        if self.actor is self.teacher:
            label = self.teacher.decide(game, actions)
        else:
            rng = game.state.random
            rng_state = rng.getstate()
            try:
                label = self.teacher.decide(game, actions)
            finally:
                rng.setstate(rng_state)
        self.rows.append((x, mask, P.action_index(label)))
        return label if self.actor is self.teacher else self.actor.decide(game, actions)


_NET = None


def _init(policy_path):
    global _NET
    torch.set_num_threads(1)
    _NET = P.load_policy_checkpoint(policy_path) if policy_path else None


def play_one(job):
    seed, teacher_name, opponent_name, out_dir, val_every = job
    teacher = BOTS[teacher_name](LEARNER)
    actor = P.PolicyPlayer(LEARNER, _NET) if _NET is not None else teacher
    rec = Recorder(LEARNER, actor, teacher)
    game = Game([rec, BOTS[opponent_name](OPPONENT)], seed=seed)
    winner = game.play()
    if not rec.rows:
        return seed, 0, None
    xs, masks, ys = zip(*rec.rows)
    np.savez(Path(out_dir) / f"game_{seed}.npz",
             features=np.stack(xs).astype(np.float32), legal_mask=np.stack(masks),
             action=np.asarray(ys, dtype=np.int64), seed=np.int64(seed),
             teacher=np.str_(teacher_name),
             split=np.str_("validation" if seed % val_every == 0 else "train"),
             feature_schema_sha256=np.str_(P.FEATURE_SCHEMA_SHA256),
             action_schema_sha256=np.str_(P.ACTION_SCHEMA_SHA256))
    return seed, len(ys), (winner == LEARNER)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--seed-start", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy", default=None, help="checkpoint to act with (DAgger); omit for BC")
    ap.add_argument("--teacher", default="value", choices=BOTS)
    ap.add_argument("--alphabeta-teacher-frac", type=float, default=0.2)
    ap.add_argument("--opponents", default="value,alphabeta,weighted")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--val-every", type=int, default=20, help="every Nth seed goes to validation")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    opps = a.opponents.split(",")
    jobs = []
    for i in range(a.games):
        seed = a.seed_start + i
        teacher = "alphabeta" if (i % 100) < int(a.alphabeta_teacher_frac * 100) else a.teacher
        jobs.append((seed, teacher, opps[i % len(opps)], a.out, a.val_every))
    t0, decisions, wins, played = time.time(), 0, 0, 0
    with Pool(a.workers, initializer=_init, initargs=(a.policy,)) as pool:
        for seed, n, won in pool.imap_unordered(play_one, jobs, chunksize=4):
            decisions += n
            played += 1
            wins += bool(won)
            if played % 200 == 0:
                print(f"{played}/{a.games} games, {decisions} decisions, {time.time()-t0:.0f}s", flush=True)
    summary = {"games": a.games, "seed_range": [a.seed_start, a.seed_start + a.games - 1],
               "decisions": decisions, "learner_win_rate": wins / max(played, 1),
               "policy": a.policy, "teacher": a.teacher, "opponents": opps,
               "seconds": round(time.time() - t0, 1)}
    (Path(a.out) / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
