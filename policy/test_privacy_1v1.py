"""Regression check on a real seeded 1v1 trajectory and action schema.

All supplied seeds must be freshly reserved before invocation. Synthetic
perturbations are applied only to a copy for a privacy invariance test; no
training examples or counterfactual games are generated.
"""
import argparse
import asyncio
import json
import os
import random
from unittest.mock import patch

import numpy as np
from catanatron import Game, RandomPlayer
import catanatron.features as feature_module
from catanatron.gym.envs import action_space
from catanatron.models.actions import generate_playable_actions
from catanatron.models.decks import RESOURCE_FREQDECK_INDEXES
from catanatron.models.enums import RESOURCES
from catanatron.models.player import Color
from catanatron.state_functions import player_key
from llm.eval_stats import SeedLedger


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("start Python with PYTHONHASHSEED=0")
    parser = argparse.ArgumentParser()
    parser.add_argument("--game-seed", type=int, required=True)
    parser.add_argument("--action-seed", type=int, required=True)
    parser.add_argument("--batch-id", required=True)
    args = parser.parse_args()
    ledger = SeedLedger("reports/used_seeds.txt")
    with ledger._locked() as file:
        batches, _, _ = ledger._read(file)
        file.seek(0)
        events = [json.loads(line) for line in file if line.strip()]
    matches = [x for x in events if x.get("event") == "reserve" and x.get("batch_id") == args.batch_id]
    if (len(matches) != 1 or batches[args.batch_id]
            or matches[0]["seeds"] != [args.game_seed, args.action_seed]
            or args.game_seed == args.action_seed):
        raise ValueError("both fresh seeds must belong to this unused reservation")
    with patch.object(feature_module, "Game", side_effect=AssertionError("implicit schema game")), \
         patch.object(action_space, "build_map", side_effect=AssertionError("implicit schema map")):
        from policy import player as policy
    random.seed(args.action_seed)
    reference = action_space.get_action_array(policy.SCHEMA_COLORS, policy.MAP_TYPE)
    if reference != policy.ACTIONS:
        raise AssertionError("frozen action schema differs from simulator")
    game = Game([RandomPlayer(Color.RED), RandomPlayer(Color.BLUE)], seed=args.game_seed)
    states = checked_actions = perturbations = 0
    for _ in range(300):
        if game.winning_color() is not None:
            break
        actor = game.state.current_color()
        opponent = next(color for color in game.state.colors if color != actor)
        actions = game.playable_actions
        features, mask, indices = policy.encode(game, actor, actions)
        if any(policy.action_index(action) != action_space.to_action_space(action, policy.SCHEMA_COLORS, policy.MAP_TYPE)
               for action in actions) or len(set(indices)) != len(indices):
            raise AssertionError("action mapping mismatch")
        if not all(mask[index] for index in indices) or not np.all(features[list(policy.BANK_FEATURE_INDICES)] == 0):
            raise AssertionError("invalid mask or unredacted bank")
        checked_actions += len(actions)
        states += 1
        key = player_key(game.state, opponent)
        source = next((r for r in RESOURCES if game.state.player_state[f"{key}_{r}_IN_HAND"] > 0), None)
        target = next((r for r in RESOURCES if r != source and
                       game.state.resource_freqdeck[RESOURCE_FREQDECK_INDEXES[r]] >= 2), None)
        if source is not None and target is not None:
            copied = game.copy()
            copied.state.player_state[f"{key}_{source}_IN_HAND"] -= 1
            copied.state.player_state[f"{key}_{target}_IN_HAND"] += 1
            copied.state.resource_freqdeck[RESOURCE_FREQDECK_INDEXES[source]] += 1
            copied.state.resource_freqdeck[RESOURCE_FREQDECK_INDEXES[target]] -= 1
            copied.playable_actions = generate_playable_actions(copied.state)
            alt_features, alt_mask, _ = policy.encode(copied, actor, copied.playable_actions)
            if not np.array_equal(features, alt_features) or not np.array_equal(mask, alt_mask):
                raise AssertionError("opponent-hand perturbation changed policy observation")
            perturbations += 1
        game.execute(game.state.random.choice(actions))
    if states < 100 or perturbations < 20:
        raise AssertionError("insufficient real-state or privacy coverage")
    with np.load("data/quarantine_unredacted/pilot/game_6000000.npz", allow_pickle=False) as old:
        old_schema_rejected = old["feature_schema_sha256"].item() != policy.FEATURE_SCHEMA_SHA256
        action_schema_unchanged = old["action_schema_sha256"].item() == policy.ACTION_SCHEMA_SHA256
    if not old_schema_rejected or not action_schema_unchanged:
        raise AssertionError("schema compatibility check failed")
    row = {"states": states, "legal_actions_checked": checked_actions, "privacy_perturbations": perturbations,
           "feature_dim": policy.FEATURE_DIM, "action_dim": policy.ACTION_DIM,
           "old_feature_schema_rejected": old_schema_rejected, "action_schema_unchanged": action_schema_unchanged,
           "implicit_schema_probes_blocked": True}
    print("REDACTION CHECK", row, flush=True)
    import qualia
    receipt = asyncio.run(qualia.table("catan-1v1-redaction-check", title="1v1 redaction regression check").write(
        [row], row_ids=[f"seed-{args.game_seed}"]))
    print("TABLE RECEIPT", receipt, flush=True)
    ledger.commit(args.batch_id)


if __name__ == "__main__":
    main()
