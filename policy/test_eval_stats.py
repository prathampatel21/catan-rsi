import concurrent.futures
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import uuid

from llm.eval_stats import SeedLedger
from policy.eval_stats import SealedManifest, independent_proportions


def outcomes(start, wins, count=100):
    return [{"seed": start + i, "win": int(i < wins)} for i in range(count)]


class TestIndependentTest(unittest.TestCase):
    def test_known_z_and_wilson_intervals(self):
        result = independent_proportions(outcomes(0, 60), outcomes(100, 40))
        self.assertAlmostEqual(result.z, math.sqrt(8))
        self.assertAlmostEqual(result.p_value, 0.00233886749, places=10)
        self.assertAlmostEqual(result.difference, 0.2)
        self.assertTrue(result.reject)
        self.assertTrue(result.normal_approx_ok)
        self.assertLess(result.candidate_interval[0], 0.6)
        self.assertGreater(result.candidate_interval[1], 0.6)

    def test_direction_ties_and_zero_variance(self):
        reverse = independent_proportions(outcomes(0, 40), outcomes(100, 60))
        self.assertFalse(reverse.reject)
        self.assertGreater(reverse.p_value, 0.5)
        tied = independent_proportions(outcomes(0, 50), outcomes(100, 50))
        self.assertEqual(tied.z, 0)
        self.assertEqual(tied.p_value, 0.5)
        for wins in (0, 10):
            result = independent_proportions(outcomes(0, wins, 10), outcomes(10, wins, 10))
            self.assertIsNone(result.z)
            self.assertEqual(result.p_value, 1.0)
            self.assertFalse(result.reject)
            self.assertFalse(result.normal_approx_ok)
        tiny = independent_proportions(outcomes(0, 1, 1), outcomes(1, 0, 1))
        self.assertFalse(tiny.normal_approx_ok)

    def test_validation(self):
        with self.assertRaises(ValueError):
            independent_proportions(outcomes(0, 1, 2), outcomes(1, 0, 2))
        with self.assertRaises(ValueError):
            independent_proportions([{"seed": 1, "win": 1}] * 2, outcomes(3, 0, 2))
        with self.assertRaises(ValueError):
            independent_proportions([{"seed": 1, "win": 2}], outcomes(2, 0, 1))
        with self.assertRaises(ValueError):
            independent_proportions([], outcomes(2, 0, 1))
        with self.assertRaises(ValueError):
            independent_proportions(outcomes(0, 1), outcomes(100, 1), alpha=0)


class TestManifest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ledger = SeedLedger(self.root / "used_seeds.txt")
        self.manifest = SealedManifest(self.root / "final.jsonl", self.ledger)
        self.hashes = dict(v1_sha256="a" * 64, champion_sha256="b" * 64, reference_sha256="c" * 64)
        self.counts = {"random": 4, "weighted": 4, "vp": 2, "other": 2}
        self.rand = patch("llm.eval_stats.secrets.randbits", side_effect=range(1, 200))
        self.uuid = patch("llm.eval_stats.uuid.uuid4", side_effect=[uuid.UUID(int=i) for i in range(1, 10)])
        self.random_mock = self.rand.start()
        self.uuid.start()
        self.addCleanup(self.rand.stop)
        self.addCleanup(self.uuid.stop)

    def initialize(self):
        self.manifest.initialize(["random", "weighted", "vp", "other"], 4,
                                 opponent_player_counts=self.counts, reference_player_count=2,
                                 champion_frozen=True, **self.hashes)

    def allocate(self):
        return self.manifest.allocate(champion_frozen=True, final_evaluation_launched=True)

    def test_requires_freeze_and_launch(self):
        with self.assertRaises(ValueError):
            self.manifest.initialize(["random", "weighted", "vp", "other"], 4,
                                     opponent_player_counts=self.counts, reference_player_count=2,
                                     **self.hashes)
        self.assertFalse(self.manifest.path.exists())
        self.initialize()
        self.random_mock.assert_not_called()
        with self.assertRaises(ValueError):
            self.manifest.allocate(champion_frozen=True)
        with self.assertRaises(ValueError):
            self.manifest.allocate(final_evaluation_launched=True)
        self.random_mock.assert_not_called()
        with self.assertRaises(FileExistsError):
            self.initialize()

    def test_invalid_counts_and_unbalanced_plans(self):
        opponents = ["random", "weighted", "vp", "other"]
        cases = [({"random": 4, "weighted": 4, "vp": 2}, 2, 4),
                 ({**self.counts, "vp": 3}, 2, 4),
                 ({**self.counts, "vp": True}, 2, 4),
                 (self.counts, 4, 4), (self.counts, 2, 2)]
        for counts, reference_count, size in cases:
            with self.subTest(counts=counts, reference_count=reference_count, size=size), self.assertRaises(ValueError):
                self.manifest.initialize(opponents, size, opponent_player_counts=counts,
                                         reference_player_count=reference_count,
                                         champion_frozen=True, **self.hashes)
        self.assertFalse(self.manifest.path.exists())
        self.random_mock.assert_not_called()

    def test_mismatched_persisted_plan_fails_closed(self):
        self.initialize()
        record = json.loads(self.manifest.path.read_text())
        record["participant_counts"]["champion|vp"] = 4
        self.manifest.path.write_text(json.dumps(record) + "\n")
        with self.assertRaises(ValueError):
            self.manifest.snapshot()
        with self.assertRaises(ValueError):
            self.allocate()
        self.random_mock.assert_not_called()

    def test_all_two_player_plan_balanced_at_two_games(self):
        opponents = ["random", "weighted", "vp", "other"]
        self.manifest.initialize(opponents, 2, opponent_player_counts={x: 2 for x in opponents},
                                 reference_player_count=2, champion_frozen=True, **self.hashes)
        self.allocate()
        for arm in self.manifest.snapshot()[0]["arms"]:
            self.assertEqual([self.manifest.claim_game(arm, i)[1] for i in range(2)], [0, 1])

    def test_two_opponent_1v1_plan_and_reference(self):
        opponents = ["alphabeta", "value"]
        self.manifest.initialize(opponents, 2, opponent_player_counts={x: 2 for x in opponents},
                                 reference_player_count=2, champion_frozen=True, **self.hashes)
        self.random_mock.assert_not_called()
        self.allocate()
        plan, allocation, _, _ = self.manifest.snapshot()
        self.assertEqual(plan["arms"], ["v1|alphabeta", "champion|alphabeta",
                                       "v1|value", "champion|value", "reference"])
        self.assertEqual(len(set(allocation["seeds"])), 10)
        for arm in plan["arms"]:
            self.assertEqual([self.manifest.claim_game(arm, i)[1] for i in range(2)], [0, 1])

    def test_nine_disjoint_arms_and_no_replay(self):
        self.initialize()
        batch_id = self.allocate()
        plan, allocation, claims, completed = self.manifest.snapshot()
        self.assertEqual(len(plan["arms"]), 9)
        self.assertIn("reference", plan["arms"])
        self.assertEqual(len(allocation["seeds"]), 36)
        self.assertEqual(len(set(allocation["seeds"])), 36)
        self.assertEqual(batch_id, allocation["batch_id"])
        self.assertEqual(len(claims), 0)
        self.assertEqual(len(completed), 0)
        seen = []
        for arm in plan["arms"]:
            for index in range(4):
                seed, seat = self.manifest.claim_game(arm, index)
                seen.append(seed)
                self.assertEqual(seat, index % plan["participant_counts"][arm])
        self.assertEqual(plan["participant_counts"]["reference"], 2)
        self.assertEqual(plan["participant_counts"]["v1|random"], 4)
        self.assertEqual(plan["participant_counts"]["champion|vp"], 2)
        self.assertEqual(len(set(seen)), 36)
        with self.assertRaises(ValueError):
            self.manifest.claim_game(plan["arms"][0], 0)
        self.manifest.complete_game(plan["arms"][0], 0, 1)
        with self.assertRaises(ValueError):
            self.manifest.complete_game(plan["arms"][0], 0, 1)
        _, _, claimed, completed = self.manifest.snapshot()
        self.assertEqual(len(claimed - completed.keys()), 35)
        self.assertEqual(self.allocate(), batch_id)
        self.assertEqual(self.random_mock.call_count, 36)

    def test_finalize_requires_completed_games_and_is_idempotent(self):
        self.initialize()
        batch = self.allocate()
        with self.assertRaises(ValueError):
            self.manifest.finalize()
        with self.assertRaises(ValueError):
            self.manifest.outcomes("v1|random")
        plan, _, _, _ = self.manifest.snapshot()
        for arm in plan["arms"]:
            for index in range(4):
                self.manifest.claim_game(arm, index)
                self.manifest.complete_game(arm, index, index % 2)
        rows = self.manifest.outcomes("v1|random")
        self.assertEqual([row["seat"] for row in rows], [0, 1, 2, 3])
        self.assertEqual([row["win"] for row in rows], [0, 1, 0, 1])
        reference_rows = self.manifest.outcomes("reference")
        self.assertEqual([row["seat"] for row in reference_rows], [0, 1, 0, 1])
        self.assertEqual([row["seat"] for row in self.manifest.outcomes("champion|vp")], [0, 1, 0, 1])
        self.assertEqual(self.manifest.finalize(), batch)
        self.assertEqual(self.manifest.finalize(), batch)

    def test_crash_after_ledger_reservation_recovers_without_redraw(self):
        self.initialize()
        from policy import eval_stats
        real_append = eval_stats._append
        def fail_allocation(file, event):
            if event["event"] == "allocate":
                raise OSError("simulated crash")
            return real_append(file, event)
        with patch("policy.eval_stats._append", side_effect=fail_allocation):
            with self.assertRaises(OSError):
                self.allocate()
        self.assertEqual(self.random_mock.call_count, 36)
        batch_id = self.allocate()
        self.assertEqual(self.random_mock.call_count, 36)
        self.assertEqual(batch_id, self.manifest.snapshot()[1]["batch_id"])

    def test_simultaneous_claims_only_one_succeeds(self):
        self.initialize()
        self.allocate()
        def claim(_):
            try:
                return self.manifest.claim_game("v1|random", 0)
            except ValueError:
                return None
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            claims = list(pool.map(claim, range(6)))
        self.assertEqual(sum(claim is not None for claim in claims), 1)

    def test_another_manifest_cannot_reserve_new_final_batch(self):
        self.initialize()
        self.allocate()
        other = SealedManifest(self.root / "other.jsonl", self.ledger)
        other.initialize(["random", "weighted", "vp", "other"], 4,
                         opponent_player_counts=self.counts, reference_player_count=2,
                         champion_frozen=True, **self.hashes)
        with self.assertRaises(ValueError):
            other.allocate(champion_frozen=True, final_evaluation_launched=True)
        self.assertEqual(self.random_mock.call_count, 36)


if __name__ == "__main__":
    unittest.main()
