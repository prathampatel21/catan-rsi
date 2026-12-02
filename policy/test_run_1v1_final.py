"""Mocked sealed-launch tests; no simulator games or real final seeds."""
from datetime import datetime
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from llm.eval_stats import SeedLedger
from policy import run_1v1_final as final
from policy.eval_stats import SealedManifest


class FakeDateTime:
    @staticmethod
    def now(zone):
        return datetime(2026, 12, 2, 10, 0, tzinfo=zone)


def fake_sealed(manifest_path, ledger_path, journal_path, arm, index, artifact):
    manifest = SealedManifest(manifest_path, SeedLedger(ledger_path))
    seed, _ = manifest.claim_game(arm, index)
    manifest.complete_game(arm, index, index % 2 == 0)
    return {"seed": seed}


class FakeTable:
    async def write(self, records, row_ids):
        return {"records": len(records)}


class TestFinalOrchestration(unittest.TestCase):
    def test_cannot_launch_before_ten_eastern(self):
        class EarlyDateTime:
            @staticmethod
            def now(zone):
                return datetime(2026, 12, 2, 9, 59, tzinfo=zone)
        with tempfile.TemporaryDirectory() as directory:
            args = ["runner", "--run-id", "test", "--v1", "missing", "--champion", "missing",
                    "--reference", "missing", "--ledger", f"{directory}/ledger", "--manifest", f"{directory}/manifest",
                    "--journal-dir", f"{directory}/journals", "--output", f"{directory}/result"]
            with patch("sys.argv", args), patch.object(final, "datetime", EarlyDateTime):
                with self.assertRaisesRegex(RuntimeError, "before 10 AM"):
                    final.main()
            self.assertFalse(Path(directory, "ledger").exists())
            self.assertFalse(Path(directory, "manifest").exists())

    def test_launch_and_finalize_all_mock_arms(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            for name in ("v1", "champion", "reference"):
                (directory / name).write_text(name)
            args = ["runner", "--run-id", "test", "--v1", str(directory / "v1"),
                    "--champion", str(directory / "champion"), "--reference", str(directory / "reference"),
                    "--games", "2", "--workers", "2", "--ledger", str(directory / "ledger"),
                    "--manifest", str(directory / "manifest"), "--journal-dir", str(directory / "journals"),
                    "--output", str(directory / "result")]
            with patch("sys.argv", args), patch.object(final, "datetime", FakeDateTime), \
                    patch.object(final, "_execute", fake_sealed), \
                    patch.object(final.qualia, "table", return_value=FakeTable()), \
                    patch("llm.eval_stats.secrets.randbits", side_effect=range(100, 110)):
                final.main()
            result = json.loads((directory / "result").read_text())
            self.assertEqual(len(result["arms"]), 5)
            self.assertTrue(all(row["complete"] and row["games"] == 2 for row in result["arms"]))
            self.assertTrue(all(row["wins"] == 1 for row in result["arms"]))
            ledger = [json.loads(row) for row in (directory / "ledger").read_text().splitlines()]
            self.assertEqual(ledger[-1]["event"], "commit")
            self.assertEqual(len(set(ledger[0]["seeds"])), 10)


if __name__ == "__main__":
    unittest.main()
