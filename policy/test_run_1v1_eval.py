"""Small mocked integration tests: no simulator games or campaign seeds."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from policy import run_1v1_eval as runner


def fake_game(game, arm):
    if game["index"] == 1 and arm["opponent"] == "value":
        raise RuntimeError("simulated worker failure")
    return {"seed": game["seed"], "seat": game["seat"], "players": 2,
            "focal": arm["focal"], "opponent": arm["opponent"],
            "status": "win" if game["index"] % 2 == 0 else "loss",
            "elapsed_seconds": 0.1}


class FakeTable:
    async def write(self, records, row_ids):
        return {"records": len(records), "row_ids": row_ids}


class TestEvaluationOrchestration(unittest.TestCase):
    def _args(self, directory, opponent="random"):
        return argparse.Namespace(run_id="mock", candidate="unused.pt", champion="also-unused.pt",
                                  opponent=opponent, games=4, seed_start=19, workers=2,
                                  ledger=f"{directory}/ledger", journal=f"{directory}/journal",
                                  output=f"{directory}/summary.json")

    def test_completed_arms_and_independent_seed_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self._args(directory)
            with patch("policy.eval_runner._validate_player"), patch.object(runner, "_execute", fake_game), \
                    patch.object(runner.qualia, "table", return_value=FakeTable()):
                runner.run(args)
            result = json.loads(Path(args.output).read_text())
            self.assertEqual([a["games"] for a in result["arms"]], [4, 4])
            self.assertEqual([a["wins"] for a in result["arms"]], [2, 2])
            self.assertFalse(result["comparison"]["reject"])
            journal = json.loads(Path(args.journal).read_text())["runs"]["mock"]
            self.assertEqual(len({g["seed"] for g in journal["games"]}), 8)
            self.assertTrue(all(g["state"] == "completed" for g in journal["games"]))
            ledger = [json.loads(row) for row in Path(args.ledger).read_text().splitlines()]
            self.assertEqual(ledger[-1]["event"], "commit")

    def test_failed_claim_is_never_replayed(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self._args(directory, opponent="value")
            with patch("policy.eval_runner._validate_player"), patch.object(runner, "_execute", fake_game):
                with self.assertRaisesRegex(RuntimeError, "claimed game failed"):
                    runner.run(args)
                with self.assertRaisesRegex(RuntimeError, "unresolved"):
                    runner.run(args)
            journal = json.loads(Path(args.journal).read_text())["runs"]["mock"]
            self.assertTrue(any(g["state"] == "started" for g in journal["games"]))
            ledger = [json.loads(row) for row in Path(args.ledger).read_text().splitlines()]
            self.assertEqual(ledger[-1]["event"], "reserve")


if __name__ == "__main__":
    unittest.main()
