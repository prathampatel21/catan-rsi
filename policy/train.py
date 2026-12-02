"""Train the masked MLP policy on one or more shard directories.

  PYTHONHASHSEED=0 python -m policy.train --data data/bc --out checkpoints/v1.pt
  PYTHONHASHSEED=0 python -m policy.train --data data/bc data/dagger1 --init checkpoints/v1.pt \
      --out checkpoints/v2.pt

Reserve --torch-seed in the shared ledger before running.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

if os.environ.get("PYTHONHASHSEED") != "0":
    raise RuntimeError("start Python with PYTHONHASHSEED=0")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from policy import player as P  # noqa: E402
from policy.shard_contract import validate_collection  # noqa: E402


def load(dirs):
    paths = sorted(p for d in dirs for p in Path(d).glob("game_*.npz"))
    info = validate_collection(paths, feature_dim=P.FEATURE_DIM, action_dim=P.ACTION_DIM,
                               feature_schema_sha256=P.FEATURE_SCHEMA_SHA256,
                               action_schema_sha256=P.ACTION_SCHEMA_SHA256)
    parts = {"train": [], "validation": []}
    for p in paths:
        with np.load(p, allow_pickle=False) as s:
            parts[s["split"].item()].append((s["features"], s["legal_mask"], s["action"]))
    out = {k: tuple(torch.from_numpy(np.concatenate(c)) for c in zip(*v)) for k, v in parts.items()}
    return out, info


def masked_loss(logits, mask, y):
    logits = logits.masked_fill(~mask, float("-inf"))
    return F.cross_entropy(logits, y), (logits.argmax(1) == y).float().mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None, help="continue from this checkpoint")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--torch-seed", type=int, required=True)
    a = ap.parse_args()
    torch.manual_seed(a.torch_seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data, info = load(a.data)
    Xtr, Mtr, Ytr = data["train"]
    Xva, Mva, Yva = (t.to(dev) for t in data["validation"])
    net = P.load_policy_checkpoint(a.init) if a.init else P.PolicyNet(a.hidden, a.layers)
    if a.init:
        a.hidden, a.layers = net.head.in_features, sum(isinstance(m, torch.nn.Linear) for m in net.body)
    else:
        net.mean.copy_(Xtr.mean(0))
        net.std.copy_(Xtr.std(0).clamp_min(1e-3))
    net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    best, t0, n = (float("inf"), None), time.time(), len(Ytr)
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, a.batch):
            b = perm[i:i + a.batch]
            loss, _ = masked_loss(net(Xtr[b].to(dev)), Mtr[b].to(dev), Ytr[b].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            vloss, vacc = masked_loss(net(Xva), Mva, Yva)
        print(f"epoch {ep+1}: val loss {vloss:.4f} val acc {vacc:.3f} ({time.time()-t0:.0f}s)", flush=True)
        if vloss < best[0]:
            best = (vloss.item(), {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                    vacc.item(), ep + 1)
    net.load_state_dict(best[1])
    meta = {"data": a.data, "collection": info, "init": a.init, "best_epoch": best[3],
            "val_loss": best[0], "val_teacher_agreement": best[2], "torch_seed": a.torch_seed}
    P.save_policy_checkpoint(net.cpu(), a.out, a.hidden, a.layers, meta)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
