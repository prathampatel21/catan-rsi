"""Verify and record a policy checkpoint's identity and validation metadata."""
import argparse
import asyncio
import hashlib
from pathlib import Path

import qualia
import torch
from policy.player import load_policy_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    path = Path(args.checkpoint)
    size = path.stat().st_size
    if size >= 50_000_000:
        raise ValueError("checkpoint exceeds the 50 MB limit")
    model = load_policy_checkpoint(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    meta = checkpoint["meta"]
    row = {"name": args.name, "path": str(path), "size_bytes": size,
           "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "parameters": sum(p.numel() for p in model.parameters()),
           "best_epoch": int(meta["best_epoch"]), "validation_loss": float(meta["val_loss"]),
           "validation_teacher_agreement": float(meta["val_teacher_agreement"]),
           "validation_decisions": int(meta["collection"]["validation_decisions"]),
           "torch_seed": int(meta["torch_seed"])}
    receipt = asyncio.run(qualia.table("catan-sequential-checkpoints", title="Sequential policy checkpoints").write(
        [row], row_ids=[args.name]))
    print("CHECKPOINT", row, "TABLE", receipt, flush=True)


if __name__ == "__main__":
    main()
