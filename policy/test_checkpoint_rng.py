"""Verify checkpoint loading preserves the PyTorch RNG and model outputs.

Reserve --torch-seed in the shared ledger immediately before invoking.
"""
import argparse
import asyncio
import json
from pathlib import Path
import tempfile

import qualia
import torch
from policy import player
from llm.eval_stats import SeedLedger


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--torch-seed", type=int, required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--expect-original", action="store_true", help="verify the original RNG-advancing behavior")
    args = parser.parse_args()
    ledger = SeedLedger("reports/used_seeds.txt")
    with ledger._locked() as handle:
        batches, _, _ = ledger._read(handle)
        handle.seek(0)
        events = [json.loads(line) for line in handle if line.strip()]
    matching = [event for event in events if event.get("event") == "reserve" and event.get("batch_id") == args.batch_id]
    if len(matching) != 1 or batches[args.batch_id] or matching[0]["seeds"] != [args.torch_seed]:
        raise ValueError("torch seed must be freshly reserved")
    torch.manual_seed(args.torch_seed)
    original = player.PolicyNet(hidden=16, layers=2).eval()
    sample = torch.randn(2, player.FEATURE_DIM)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "checkpoint.pt"
        player.save_policy_checkpoint(original, path, 16, 2)
        before = torch.random.get_rng_state().clone()
        loaded = player.load_policy_checkpoint(path)
        preserved = torch.equal(before, torch.random.get_rng_state())
        outputs_match = torch.equal(original(sample), loaded(sample))
        if preserved == args.expect_original or not outputs_match:
            raise AssertionError(f"RNG preserved: {preserved}; outputs match: {outputs_match}")
    row = {"mode": "original" if args.expect_original else "corrected", "torch_seed": args.torch_seed,
           "rng_preserved": preserved, "outputs_match": outputs_match}
    receipt = asyncio.run(qualia.table("catan-checkpoint-rng-regression", title="Checkpoint loading RNG regression").write(
        [row], row_ids=[f"seed-{args.torch_seed}"]))
    print("CHECKPOINT REGRESSION", row, "TABLE", receipt, flush=True)
    ledger.commit(args.batch_id)


if __name__ == "__main__":
    main()
