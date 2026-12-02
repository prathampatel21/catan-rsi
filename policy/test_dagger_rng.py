"""Check that a DAgger label query does not advance a real game's RNG.

The game seed must be freshly reserved in the shared ledger before this script
is invoked. The test does not save training examples or play a counterfactual
game; it inspects one state and restores the game RNG around probe calls.
"""
import argparse
import asyncio
import json
import os

from catanatron import Game, RandomPlayer
from catanatron.models.player import Color, Player
from catanatron.players.value import ValueFunctionPlayer
from llm.eval_stats import SeedLedger
from policy.collect import Recorder
from policy import player as policy


class FirstLegalPlayer(Player):
    def decide(self, game, actions):
        return actions[0]


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("start Python with PYTHONHASHSEED=0")
    parser = argparse.ArgumentParser()
    parser.add_argument("--game-seed", type=int, required=True)
    parser.add_argument("--batch-id", required=True)
    args = parser.parse_args()
    ledger = SeedLedger("reports/used_seeds.txt")
    with ledger._locked() as file:
        batches, _, _ = ledger._read(file)
        file.seek(0)
        events = [json.loads(line) for line in file if line.strip()]
    matches = [x for x in events if x.get("event") == "reserve" and x.get("batch_id") == args.batch_id]
    if len(matches) != 1 or batches[args.batch_id] or matches[0]["seeds"] != [args.game_seed]:
        raise ValueError("game seed must be freshly reserved for this check")
    game = Game([RandomPlayer(Color.RED), RandomPlayer(Color.BLUE)], seed=args.game_seed)
    inspected = 0
    for tick in range(500):
        if game.winning_color() is not None:
            break
        actions = game.playable_actions
        if len(actions) > 1:
            teacher = ValueFunctionPlayer(game.state.current_color())
            before = game.state.random.getstate()
            expected_label = teacher.decide(game, actions)
            query_changed_rng = game.state.random.getstate() != before
            game.state.random.setstate(before)
            inspected += 1
            if query_changed_rng:
                recorder = Recorder(game.state.current_color(), FirstLegalPlayer(game.state.current_color()), teacher)
                selected = recorder.decide(game, actions)
                preserved = game.state.random.getstate() == before
                if not preserved or selected != actions[0] or len(recorder.rows) != 1:
                    raise AssertionError("DAgger label query changed RNG or actor selection")
                if recorder.rows[0][2] != policy.action_index(expected_label):
                    raise AssertionError("recorded label differs from the teacher choice")
                result = {"inspected_nonforced_states": inspected, "witness_step": tick,
                          "original_query_changed_rng": True, "recorder_preserved_rng": preserved,
                          "actor_action_preserved": True, "teacher_label_preserved": True}
                print("DAGGER REGRESSION", result, flush=True)
                import qualia
                receipt = asyncio.run(qualia.table("catan-dagger-rng-regression", title="DAgger teacher-query regression").write(
                    [result], row_ids=[f"seed-{args.game_seed}"]))
                print("TABLE RECEIPT", receipt, flush=True)
                ledger.commit(args.batch_id)
                return
        game.execute(game.state.random.choice(actions))
    raise AssertionError("no RNG-changing teacher query found in this trajectory")


if __name__ == "__main__":
    main()
