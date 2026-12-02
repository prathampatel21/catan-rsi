import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import uuid

from llm.eval_stats import SeedLedger
from policy.eval_stats import SealedManifest
from policy.eval_runner import RunJournal, compare_arms, run_dev, run_sealed_game, summarize


def fake_result(seed, seat, players, focal, opponent, checkpoint=None, **kwargs):
    return {"seed": seed, "seat": seat, "players": players, "focal": focal,
            "opponent": opponent, "status": "draw" if seat == 0 else "win",
            "winning_color": None, "elapsed_seconds": 0.01, "turns": 1}


class TestRunner(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ledger = SeedLedger(self.root / "seeds.txt")
        self.journal = RunJournal(self.root / "runs.json")
        self.journal.initialize()
        self.env = patch.dict(os.environ, {"PYTHONHASHSEED": "0"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.arms = [{"name": side, "players": 2, "games": 2, "focal": "random",
                      "opponent": "weighted", "checkpoint": None}
                     for side in ("candidate", "champion")]

    def test_unique_reservation_draws_and_resumption(self):
        self.journal.plan("test", self.arms, 4800000, self.ledger)
        with self.assertRaises(ValueError):
            summarize(self.journal.snapshot("test"))
        with patch("policy.eval_runner._play_reserved", side_effect=fake_result) as play:
            run_dev(self.journal, self.ledger, "test")
            self.assertEqual(play.call_count, 4)
            run_dev(self.journal, self.ledger, "test")
            self.assertEqual(play.call_count, 4)
        run = self.journal.snapshot("test")
        self.assertEqual(len({g["seed"] for g in run["games"]}), 4)
        stats = summarize(run)
        self.assertEqual([x["draws"] for x in stats], [1, 1])
        self.assertEqual([x["wins"] for x in stats], [1, 1])
        self.assertFalse(compare_arms(run, "candidate", "champion").reject)
        self.assertEqual(json.loads(self.journal.path.read_text())["runs"]["test"]["batch_id"], run["batch_id"])

    def test_interrupted_game_is_not_replayed(self):
        self.journal.plan("test", self.arms, 4800100, self.ledger)
        self.journal.claim("test", "candidate", 0)
        with patch("policy.eval_runner._play_reserved") as play:
            with self.assertRaises(ValueError):
                run_dev(self.journal, self.ledger, "test")
            play.assert_not_called()

    def test_missing_checkpoint_and_collision_fail_before_games(self):
        missing = [{**self.arms[0], "focal": "policy", "checkpoint": str(self.root / "missing.pt")}]
        with self.assertRaises(ValueError):
            self.journal.plan("bad", missing, 4800200, self.ledger)
        self.assertFalse(self.ledger.path.exists())
        self.journal.plan("ok", self.arms, 4800200, self.ledger)
        with self.assertRaises(ValueError):
            self.journal.plan("collision", self.arms, 4800200, self.ledger)

    def test_sealed_requires_flags_and_records_draw(self):
        artifact = self.root / "reference.bin"
        artifact.write_bytes(b"frozen reference")
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
        manifest = SealedManifest(self.root / "manifest.jsonl", self.ledger)
        names = ["random", "weighted", "value", "alphabeta"]
        manifest.initialize(names, 4, opponent_player_counts={name: 2 for name in names},
                            reference_player_count=2, v1_sha256="a" * 64, champion_sha256="b" * 64,
                            reference_sha256=digest, champion_frozen=True)
        with patch("llm.eval_stats.secrets.randbits", side_effect=range(100, 200)), \
             patch("llm.eval_stats.uuid.uuid4", return_value=uuid.UUID(int=1)):
            manifest.allocate(champion_frozen=True, final_evaluation_launched=True)
        with patch("policy.eval_runner._play_reserved", side_effect=fake_result) as play:
            with self.assertRaises(ValueError):
                run_sealed_game(manifest, self.journal, "reference", 0, "value", "alphabeta", artifact=artifact)
            play.assert_not_called()
            outcome = run_sealed_game(manifest, self.journal, "reference", 0, "value", "alphabeta",
                                      artifact=artifact, champion_frozen=True, final_evaluation_launched=True)
            self.assertEqual(outcome["status"], "draw")
            with self.assertRaises(ValueError):
                run_sealed_game(manifest, self.journal, "reference", 0, "value", "alphabeta",
                                artifact=artifact, champion_frozen=True, final_evaluation_launched=True)
        self.assertEqual(manifest.snapshot()[3][("reference", 0)], 0)
        document = json.loads(self.journal.path.read_text())
        self.assertEqual(next(iter(document["runs"].values()))["sealed_result"]["status"], "draw")

    def test_deadline_prevents_reservation(self):
        with patch("policy.eval_runner.time.time", return_value=1796227200):
            with self.assertRaises(RuntimeError):
                self.journal.plan("late", self.arms, 4800300, self.ledger)
        self.assertFalse(self.ledger.path.exists())


if __name__ == "__main__":
    unittest.main()
