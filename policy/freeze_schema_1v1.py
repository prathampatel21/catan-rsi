"""Freeze the 1v1 simulator schema using uniquely reserved setup seeds.

The generated JSON is schema metadata, not game data. Existing source hashes
are checked against a prior local shard before the schema is written.
"""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
from catanatron import Game
from catanatron.features import create_sample
from catanatron.gym.envs import action_space
from catanatron.models.map import BASE_MAP_TEMPLATE, CatanMap
from catanatron.models.player import Color, SimplePlayer
from llm.eval_stats import SeedLedger


class IdentitySampler:
    """Supply deterministic board permutations without drawing randomness."""
    def sample(self, population, count):
        return list(population)[:count]


def encode_value(value):
    if isinstance(value, Color):
        return {"color": value.name}
    if isinstance(value, tuple):
        return {"tuple": [encode_value(item) for item in value]}
    if value is None or type(value) in (int, str):
        return value
    raise TypeError(f"unsupported action schema value: {type(value).__name__}")


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("start Python with PYTHONHASHSEED=0")
    parser = argparse.ArgumentParser()
    parser.add_argument("--game-seed", type=int, required=True)
    parser.add_argument("--action-seed", type=int, required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.game_seed == args.action_seed:
        raise ValueError("setup seeds must differ")
    output = Path(args.out)
    if output.exists():
        raise FileExistsError(output)
    ledger = SeedLedger("reports/used_seeds.txt")
    with ledger._locked() as ledger_file:
        batches, _, _ = ledger._read(ledger_file)
        ledger_file.seek(0)
        records = [json.loads(line) for line in ledger_file if line.strip()]
    reservations = [r for r in records if r.get("event") == "reserve" and r.get("batch_id") == args.batch_id]
    if len(reservations) != 1 or batches[args.batch_id] or reservations[0]["seeds"] != [args.game_seed, args.action_seed]:
        raise ValueError("setup seeds must be reserved and unused for this schema batch")
    board = CatanMap.from_template(BASE_MAP_TEMPLATE, rng=IdentitySampler())
    game = Game([SimplePlayer(Color.RED), SimplePlayer(Color.BLUE)], seed=args.game_seed, catan_map=board)
    features = sorted(create_sample(game, Color.RED).keys())
    random.seed(args.action_seed)
    actions = action_space.get_action_array((Color.RED, Color.BLUE), "BASE")
    feature_hash = hashlib.sha256("\n".join(features).encode()).hexdigest()
    action_hash = hashlib.sha256(repr(actions).encode()).hexdigest()
    with np.load(args.reference, allow_pickle=False) as reference:
        if feature_hash != reference["feature_schema_sha256"].item() or action_hash != reference["action_schema_sha256"].item():
            raise ValueError("frozen schema does not match original 1v1 shard")
    if len(features) != 614 or len(actions) != 332:
        raise ValueError("unexpected schema dimensions")
    payload = {"version": 1, "features": features,
               "actions": [[kind.name, encode_value(value)] for kind, value in actions],
               "original_feature_schema_sha256": feature_hash, "action_schema_sha256": action_hash}
    with output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    ledger.commit(args.batch_id)
    print(f"Frozen {len(features)} features and {len(actions)} actions; original schemas matched", flush=True)


if __name__ == "__main__":
    main()
