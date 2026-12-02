"""Validate collected 1v1 shards and record a reproducible BC manifest.

Pass an explicit shell-expanded list of game shards. This script reads real
collector outputs; it does not generate games or alter training data.
"""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
from pathlib import Path

import numpy as np
import qualia
from tqdm import tqdm
from llm.eval_stats import SeedLedger
from policy import player as P
from policy.shard_contract import validate_collection


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("start Python with PYTHONHASHSEED=0")
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--requested-games", type=int, required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--collector-log", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--phase", default="bc_redacted", help="collection phase identifier")
    parser.add_argument("--actor-checkpoint", default=None, help="policy checkpoint used to collect DAgger")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    if args.requested_games < 1:
        raise ValueError("requested game count must be positive")
    ledger = SeedLedger("reports/used_seeds.txt")
    with ledger._locked() as ledger_file:
        batches, _, _ = ledger._read(ledger_file)
        ledger_file.seek(0)
        events = [json.loads(line) for line in ledger_file if line.strip()]
    matches = [event for event in events if event.get("event") == "reserve" and event.get("batch_id") == args.batch_id]
    if (len(matches) != 1 or matches[0]["seeds"] != list(range(args.seed_start, args.seed_start + args.requested_games))
            or (batches[args.batch_id] and not args.dry_run)):
        raise ValueError("manifest seeds do not match an unused ledger reservation")
    stats = validate_collection(args.files, feature_dim=P.FEATURE_DIM, action_dim=P.ACTION_DIM,
                                feature_schema_sha256=P.FEATURE_SCHEMA_SHA256,
                                action_schema_sha256=P.ACTION_SCHEMA_SHA256, io_workers=6, progress=True)
    def read_metadata(path):
        with np.load(path, allow_pickle=False) as shard:
            if not np.all(shard["features"][:, list(P.BANK_FEATURE_INDICES)] == 0):
                raise ValueError("unredacted bank features in shard")
            return int(shard["seed"].item()), shard["teacher"].item(), len(shard["action"])
    games_by_teacher, decisions_by_teacher, seeds = {}, {}, set()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for seed, teacher, decisions in tqdm(pool.map(read_metadata, args.files), total=len(args.files),
                                              desc="Check redaction", unit="shard"):
            if seed in seeds or not args.seed_start <= seed < args.seed_start + args.requested_games:
                raise ValueError("shard seed is duplicated or outside the reserved range")
            seeds.add(seed)
            games_by_teacher[teacher] = games_by_teacher.get(teacher, 0) + 1
            decisions_by_teacher[teacher] = decisions_by_teacher.get(teacher, 0) + decisions
    total_decisions = stats["train_decisions"] + stats["validation_decisions"]
    if len(seeds) != stats["games"] or sum(decisions_by_teacher.values()) != total_decisions:
        raise ValueError("shard count or decision totals do not reconcile")
    summary_path = Path(args.summary)
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
    if summary is not None:
        if (summary["games"] != args.requested_games or summary["decisions"] != total_decisions
                or len(seeds) != args.requested_games or summary["policy"] != args.actor_checkpoint):
            raise ValueError("collector summary and shard totals disagree")
        elapsed = float(summary["seconds"])
    else:
        progress = re.findall(r"(\d+)/(\d+) games, (\d+) decisions, (\d+)s", Path(args.collector_log).read_text())
        if not progress:
            raise ValueError("partial collection has no recorded progress time")
        elapsed = float(progress[-1][3])
    manifest = {"phase": args.phase, "actor_checkpoint": args.actor_checkpoint,
                "requested_games": args.requested_games,
                "completed_shards": len(seeds), "complete": summary is not None,
                "seed_start": args.seed_start, "reserved_seed_end": args.seed_start + args.requested_games - 1,
                "seed_batch_id": args.batch_id, "train_decisions": stats["train_decisions"],
                "validation_decisions": stats["validation_decisions"],
                "validation_fraction": stats["validation_fraction"], "feature_dim": P.FEATURE_DIM,
                "action_dim": P.ACTION_DIM, "feature_schema_sha256": P.FEATURE_SCHEMA_SHA256,
                "action_schema_sha256": P.ACTION_SCHEMA_SHA256, "games_by_teacher": games_by_teacher,
                "decisions_by_teacher": decisions_by_teacher, "bank_redacted": True,
                "elapsed_seconds": elapsed, "data_committed": False}
    print("VALIDATED BC MANIFEST", json.dumps(manifest, sort_keys=True), flush=True)
    if args.dry_run:
        return
    row = {"phase": f"{args.phase}_{'full' if summary is not None else 'partial'}",
           "games": len(seeds), "decisions": total_decisions, "seconds": elapsed,
           "feature_dim": P.FEATURE_DIM, "action_dim": P.ACTION_DIM,
           "validation_decisions": stats["validation_decisions"], "train_decisions": stats["train_decisions"]}
    table_name = "catan-sequential-bc-collection" if args.phase == "bc_redacted" else "catan-sequential-dagger-collection"
    receipt = asyncio.run(qualia.table(table_name).write(
        [row], row_ids=[f"{args.phase}-{args.seed_start}-{len(seeds)}"]))
    print("TABLE RECEIPT", receipt, flush=True)
    out = Path(args.out)
    tmp = Path(str(out) + ".tmp")
    with tmp.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, sort_keys=True)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(tmp, out)
    if manifest["complete"]:
        SeedLedger("reports/used_seeds.txt").commit(args.batch_id)


if __name__ == "__main__":
    main()
