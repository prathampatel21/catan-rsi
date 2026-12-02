"""Train the masked MLP policy on one or more shard directories.

  PYTHONHASHSEED=0 python -m policy.train --data data/bc --out checkpoints/v1.pt
  PYTHONHASHSEED=0 python -m policy.train --data data/bc data/dagger1 --init checkpoints/v1.pt \
      --out checkpoints/v2.pt

Reserve --torch-seed in the shared ledger before running.
"""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
import time
from pathlib import Path

import numpy as np
import qualia
from tqdm import tqdm

if os.environ.get("PYTHONHASHSEED") != "0":
    raise RuntimeError("start Python with PYTHONHASHSEED=0")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from policy import player as P  # noqa: E402
from policy.shard_contract import validate_collection  # noqa: E402


def load(dirs, io_workers=6):
    paths = sorted(p for d in dirs for p in Path(d).glob("game_*.npz"))
    info = validate_collection(paths, feature_dim=P.FEATURE_DIM, action_dim=P.ACTION_DIM,
                               feature_schema_sha256=P.FEATURE_SCHEMA_SHA256,
                               action_schema_sha256=P.ACTION_SCHEMA_SHA256,
                               io_workers=io_workers, progress=True)
    def read_shard(path):
        with np.load(path, allow_pickle=False) as shard:
            return shard["split"].item(), (shard["features"], shard["legal_mask"], shard["action"])
    parts = {"train": [], "validation": []}
    with ThreadPoolExecutor(max_workers=io_workers) as pool:
        for split, arrays in tqdm(pool.map(read_shard, paths), total=len(paths), desc="Load shards", unit="shard"):
            parts[split].append(arrays)
    out = {k: tuple(torch.from_numpy(np.concatenate(c)) for c in zip(*v)) for k, v in parts.items()}
    return out, info


def masked_loss(logits, mask, y):
    if mask.dtype != torch.bool or mask.shape != logits.shape or not bool(mask.any(dim=1).all()):
        raise ValueError("each decision must have a nonempty Boolean legal-action mask")
    if y.ndim != 1 or len(y) != len(logits) or bool((y < 0).any()) or bool((y >= logits.shape[1]).any()):
        raise ValueError("target action indices are invalid")
    if not bool(mask.gather(1, y[:, None]).all()):
        raise ValueError("target action is not legal")
    if not bool(torch.isfinite(logits[mask]).all()):
        raise FloatingPointError("nonfinite legal logits")
    logits = logits.masked_fill(~mask, float("-inf"))
    loss = F.cross_entropy(logits, y)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("nonfinite masked cross-entropy")
    return loss, (logits.argmax(1) == y).float().mean()


def assert_finite_training_state(net, optimizer):
    """Fail before continuing with a nonfinite parameter or optimizer state."""
    tensors = [p.detach() for p in net.parameters()]
    tensors.extend(value for state in optimizer.state.values() for value in state.values()
                   if isinstance(value, torch.Tensor))
    device = next(net.parameters()).device
    if tensors and not bool(torch.stack([torch.isfinite(value).all().to(device) for value in tensors]).all()):
        raise FloatingPointError("nonfinite parameter or optimizer state")


def save_last_valid(net, out, hidden, layers, meta):
    """Atomically preserve a loadable valid model before or during training."""
    path = Path(str(out) + ".last-valid.pt")
    tmp = Path(str(path) + ".tmp")
    P.save_policy_checkpoint(net, tmp, hidden, layers, meta)
    if tmp.stat().st_size >= 50_000_000:
        tmp.unlink()
        raise ValueError("checkpoint exceeds the 50 MB limit")
    os.replace(tmp, path)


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
    if a.epochs < 1 or a.batch < 1 or a.hidden < 1 or a.layers < 1 or a.lr <= 0:
        raise ValueError("training dimensions, epochs, batch and learning rate must be positive")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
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
    assert_finite_training_state(net, opt)
    save_last_valid(net, a.out, a.hidden, a.layers, {"status": "initial_valid", "torch_seed": a.torch_seed})
    metrics = qualia.table(f"catan-1v1-training-{a.torch_seed}", title="1v1 policy training metrics")
    best, t0, n = (float("inf"), None), time.time(), len(Ytr)
    for ep in range(a.epochs):
        epoch_start = time.perf_counter()
        net.train()
        epoch_lr = float(opt.param_groups[0]["lr"])
        train_loss_sum = 0.0
        train_correct_sum = 0.0
        perm = torch.randperm(n)
        for i in tqdm(range(0, n, a.batch), desc=f"Epoch {ep + 1}/{a.epochs}", unit="batch"):
            b = perm[i:i + a.batch]
            loss, accuracy = masked_loss(net(Xtr[b].to(dev)), Mtr[b].to(dev), Ytr[b].to(dev))
            opt.zero_grad()
            loss.backward()
            gradients = [torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None]
            if gradients and not bool(torch.stack(gradients).all()):
                raise FloatingPointError("nonfinite training gradient")
            opt.step()
            assert_finite_training_state(net, opt)
            train_loss_sum += float(loss.detach().item()) * len(b)
            train_correct_sum += float(accuracy.detach().item()) * len(b)
        sched.step()
        net.eval()
        with torch.no_grad():
            vloss, vacc = masked_loss(net(Xva), Mva, Yva)
        print(f"epoch {ep+1}: val loss {vloss:.4f} val acc {vacc:.3f} ({time.time()-t0:.0f}s)", flush=True)
        if vloss < best[0]:
            best = (vloss.item(), {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                    vacc.item(), ep + 1)
            save_last_valid(net, a.out, a.hidden, a.layers,
                            {"status": "best_valid", "epoch": ep + 1, "torch_seed": a.torch_seed})
        epoch_seconds = time.perf_counter() - epoch_start
        train_loss = train_loss_sum / n
        row = {"epoch": int(ep + 1), "train_loss": train_loss,
               "train_teacher_accuracy": train_correct_sum / n,
               "validation_loss": float(vloss.item()), "validation_teacher_accuracy": float(vacc.item()),
               "loss_gap": float(vloss.item()) - train_loss, "learning_rate": epoch_lr,
               "epoch_seconds": epoch_seconds, "train_examples_per_second": n / epoch_seconds,
               "elapsed_seconds": float(time.time() - t0), "train_decisions": int(n),
               "validation_decisions": int(len(Yva))}
        receipt = asyncio.run(metrics.write([row], row_ids=[f"epoch-{ep + 1}"]))
        print("TRAINING TABLE", receipt, flush=True)
    net.load_state_dict(best[1])
    meta = {"data": a.data, "collection": info, "init": a.init, "best_epoch": best[3],
            "val_loss": best[0], "val_teacher_agreement": best[2], "torch_seed": a.torch_seed}
    final_tmp = Path(str(a.out) + ".tmp")
    P.save_policy_checkpoint(net.cpu(), final_tmp, a.hidden, a.layers, meta)
    if final_tmp.stat().st_size >= 50_000_000:
        final_tmp.unlink()
        raise ValueError("checkpoint exceeds the 50 MB limit")
    os.replace(final_tmp, a.out)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
