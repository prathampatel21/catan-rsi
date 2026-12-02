"""Register historical and calibration seeds in the shared reservation ledger.

Individual source logs preserve repeated uses and descriptions. This script
only reserves previously unseen seeds; it does not authorize their reuse for a
new training, gate, or final-evaluation batch.
"""
import json
import os
from pathlib import Path

from eval_stats import SeedLedger

if os.environ.get("PYTHONHASHSEED") != "0":
    raise SystemExit("Set PYTHONHASHSEED=0 before starting Python")

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def collect_seeds():
    seeds = set()
    for name in ("baseline_random.json", "baseline_weighted.json", "baseline_vp.json"):
        result = json.loads((REPORTS / name).read_text())
        seeds.update(range(result["seed_start"], result["seed_end"] + 1))
    for name in ("inference_used_seeds.txt", "simulator_used_seeds.txt"):
        for line in (REPORTS / name).read_text().splitlines():
            if line.strip():
                seeds.add(int(line.split()[0]))
    return seeds


def main():
    ledger = SeedLedger(REPORTS / "used_seeds.txt")
    with ledger._locked() as handle:
        _, recorded, _ = ledger._read(handle)
    missing = sorted(collect_seeds() - recorded)
    if missing:
        batch = ledger.reserve(missing, phase="historical-and-phase0",
                               purpose="Prior baseline ranges and calibration source seed logs")
        ledger.commit(batch)
    print(f"Unique known seeds: {len(collect_seeds())}; newly recorded: {len(missing)}")


if __name__ == "__main__":
    main()
