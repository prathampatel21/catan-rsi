import concurrent.futures
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from llm.eval_stats import SeedLedger, paired_mcnemar, wilson_95


def rows(wins):
    return [{"seed": i + 100, "seat": i % 4, "win": win} for i, win in enumerate(wins)]


def reserve_in_process(path):
    try:
        return SeedLedger(path).reserve([100, 101], phase="dev", purpose="test")
    except ValueError:
        return None


class TestStatistics(unittest.TestCase):
    def test_wilson_examples_and_boundaries(self):
        lo, hi = wilson_95(133, 400)
        self.assertAlmostEqual(lo, 0.2881, places=4)
        self.assertAlmostEqual(hi, 0.3801, places=4)
        self.assertEqual(wilson_95(0, 10)[0], 0.0)
        self.assertAlmostEqual(wilson_95(10, 10)[1], 1.0)
        for args in [(0, 0), (-1, 10), (11, 10), (True, 2), (1.0, 2)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                wilson_95(*args)

    def test_exact_one_sided_and_direction(self):
        result = paired_mcnemar(rows([1, 1, 1, 1, 1]), rows([0, 0, 0, 0, 1]))
        self.assertEqual((result.candidate_only, result.champion_only), (4, 0))
        self.assertEqual(result.p_value, 0.0625)
        self.assertTrue(result.reject)
        reverse = paired_mcnemar(rows([0, 0, 0, 0]), rows([1, 1, 1, 1]))
        self.assertEqual(reverse.p_value, 1.0)
        self.assertFalse(reverse.reject)
        self.assertFalse(paired_mcnemar(rows([1, 1, 1]), rows([0, 0, 0])).reject)
        tie = paired_mcnemar(rows([1, 0]), rows([1, 0]))
        self.assertEqual(tie.p_value, 1.0)
        self.assertFalse(tie.reject)
        mixed = paired_mcnemar(rows([1, 1, 1, 0]), rows([0, 0, 0, 1]))
        self.assertEqual(mixed.p_value, 5 / 16)

    def test_validation_and_unordered_pairing(self):
        self.assertTrue(paired_mcnemar(rows([1] * 4), list(reversed(rows([0] * 4)))).reject)
        with self.assertRaises(ValueError):
            paired_mcnemar(rows([1, 0]), rows([0]))
        with self.assertRaises(ValueError):
            paired_mcnemar(rows([1]) * 2, rows([0]) * 2)
        with self.assertRaises(ValueError):
            paired_mcnemar([], [])
        for bad in [{"seed": 1, "seat": 0, "win": 2},
                    {"seed": 1, "seat": 0, "win": 1.0},
                    {"seed": 1, "win": 1},
                    {"seed": 1, "seat": 4, "win": 1},
                    {"seed": -1, "seat": 0, "win": 1}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                paired_mcnemar([bad], [bad])


class TestLedger(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "reports" / "used_seeds.txt"
        self.ledger = SeedLedger(self.path)

    def test_reserve_commit_and_permanent_burn(self):
        batch = self.ledger.reserve([123, 124], phase="dev", purpose="comparison")
        with self.assertRaises(ValueError):
            self.ledger.reserve([124, 125], phase="dev", purpose="collision")
        with self.assertRaises(ValueError):
            self.ledger.reserve([1, 1], phase="dev", purpose="duplicates")
        with self.assertRaises(ValueError):
            self.ledger.reserve([2], phase="final", purpose="bypass")
        with self.assertRaises(ValueError):
            self.ledger.reserve([2], phase="dev", purpose=" ")
        self.ledger.commit(batch)
        with self.assertRaises(ValueError):
            self.ledger.commit(batch)
        with self.assertRaises(ValueError):
            self.ledger.reserve([123], phase="dev", purpose="reuse")
        records = self.path.read_text().splitlines()
        reservation = json.loads(records[0])
        self.assertEqual(reservation["seeds"], [123, 124])
        self.assertEqual((reservation["phase"], reservation["purpose"]), ("dev", "comparison"))
        self.assertEqual(len(records), 2)

    def test_concurrent_overlapping_reservations(self):
        def reserve(_):
            try:
                return SeedLedger(self.path).reserve([100, 101], phase="dev", purpose="test")
            except ValueError:
                return None
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(reserve, range(8)))
        self.assertEqual(sum(result is not None for result in results), 1)
        self.assertEqual(len(self.path.read_text().splitlines()), 1)

    def test_cross_process_overlapping_reservations(self):
        with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(reserve_in_process, [str(self.path)] * 8))
        self.assertEqual(sum(result is not None for result in results), 1)
        self.assertEqual(len(self.path.read_text().splitlines()), 1)

    def test_final_requires_explicit_launch_and_burns_on_reservation(self):
        with patch("llm.eval_stats.secrets.randbits", side_effect=[2**100, 2**100, 2**100 + 1]) as mock_random:
            with self.assertRaises(ValueError):
                self.ledger.allocate_sealed_batch(2, purpose="final", final_evaluation_launched=True)
            with self.assertRaises(ValueError):
                self.ledger.allocate_sealed_batch(2, purpose="final", champion_frozen=True)
            mock_random.assert_not_called()
            batch, seeds = self.ledger.allocate_sealed_batch(
                2, purpose="champion comparison", champion_frozen=True, final_evaluation_launched=True)
            self.assertEqual(seeds, [2**100, 2**100 + 1])
            self.assertEqual(mock_random.call_count, 3)
            with self.assertRaises(ValueError):
                self.ledger.allocate_sealed_batch(2, purpose="final", champion_frozen=True,
                                                  final_evaluation_launched=True)
            with self.assertRaises(ValueError):
                self.ledger.reserve([seeds[0]], phase="dev", purpose="reuse")
        reservation = json.loads(self.path.read_text().splitlines()[0])
        self.assertEqual(reservation["seeds"], seeds)
        self.assertEqual((reservation["phase"], reservation["purpose"]),
                         ("final", "champion comparison"))
        self.ledger.commit(batch)
        self.assertEqual(json.loads(self.path.read_text().splitlines()[-1])["event"], "commit")

    def test_final_skips_previously_used_seed(self):
        self.ledger.reserve([900], phase="dev", purpose="historic evaluation")
        with patch("llm.eval_stats.secrets.randbits", side_effect=[900, 901]):
            _, seeds = self.ledger.allocate_sealed_batch(
                1, purpose="final comparison", champion_frozen=True,
                final_evaluation_launched=True)
        self.assertEqual(seeds, [901])

    def test_corruption_fails_closed(self):
        self.ledger.reserve([5], phase="dev", purpose="corruption test")
        with self.path.open("a") as file:
            file.write('{"event":')
        with self.assertRaises(ValueError):
            self.ledger.reserve([6], phase="dev", purpose="corruption test")
        with self.assertRaises(ValueError):
            self.ledger.commit("missing")


if __name__ == "__main__":
    unittest.main()
