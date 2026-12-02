"""Run fresh-seed 1v1 development evaluations using the fail-closed journal.

Games run in worker processes, but planning, claims, recording, and the seed
ledger remain centralized. Started games are never replayed after interruption.
This script is not the sealed-final runner.
"""
import argparse
import asyncio
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
import json
from pathlib import Path

import qualia
from llm.eval_stats import SeedLedger
from policy.eval_runner import RunJournal, _play_reserved, _require_environment, compare_arms, summarize


def _worker_init():
    import torch
    torch.set_num_threads(1)


def _execute(game, arm):
    return _play_reserved(game["seed"], game["seat"], 2, arm["focal"],
                          arm["opponent"], arm["checkpoint"])


def run(args):
    _require_environment()
    if args.games <= 0 or args.games % 2 or args.workers <= 0:
        raise ValueError("games must be positive and even; workers must be positive")
    arms = [{"name": "candidate", "players": 2, "games": args.games,
             "focal": "policy", "opponent": args.opponent, "checkpoint": args.candidate}]
    if args.champion:
        arms.append({"name": "champion", "players": 2, "games": args.games,
                     "focal": "policy", "opponent": args.opponent, "checkpoint": args.champion})
    journal = RunJournal(args.journal)
    journal.initialize()
    ledger = SeedLedger(args.ledger)
    journal.plan(args.run_id, arms, args.seed_start, ledger)
    snapshot = journal.snapshot(args.run_id)
    if any(g["state"] == "started" for g in snapshot["games"]):
        raise RuntimeError("previously started games are unresolved and cannot be replayed")
    with ledger._locked() as handle:
        batches, _, _ = ledger._read(handle)
        handle.seek(0)
        records = [json.loads(line) for line in handle if line.strip()]
        matches = [r for r in records if r.get("event") == "reserve"
                   and r.get("batch_id") == snapshot["batch_id"]]
        if (len(matches) != 1 or matches[0].get("sealed") is not False
                or matches[0].get("purpose") != f"evaluation:{args.run_id}"
                or matches[0].get("seeds") != [g["seed"] for g in snapshot["games"]]):
            raise ValueError("journal and reservation disagree")
        if batches[snapshot["batch_id"]] and any(g["state"] != "completed" for g in snapshot["games"]):
            raise ValueError("committed reservation has incomplete games")
    pending = iter(g for g in snapshot["games"] if g["state"] == "pending")
    arm_by_name = {arm["name"]: arm for arm in arms}
    count = sum(g["state"] == "completed" for g in snapshot["games"])
    active = {}
    error = None
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        def submit_next():
            try:
                game = next(pending)
            except StopIteration:
                return False
            _require_environment()
            claimed = journal.claim(args.run_id, game["arm"], game["index"])
            active[pool.submit(_execute, claimed, arm_by_name[game["arm"]])] = claimed
            return True

        for _ in range(args.workers):
            if not submit_next():
                break
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                claimed = active.pop(future)
                try:
                    result = future.result()
                    journal.complete(args.run_id, claimed["arm"], claimed["index"], result)
                    count += 1
                    if count % 20 == 0 or count == len(snapshot["games"]):
                        print(f"{args.run_id}: {count}/{len(snapshot['games'])} games", flush=True)
                except Exception as exc:
                    error = error or exc
            if error is None:
                for _ in range(len(done)):
                    if not submit_next():
                        break
    if error is not None:
        raise RuntimeError("a claimed game failed; inspect the journal, never replay it") from error
    final = journal.snapshot(args.run_id)
    summary = summarize(final)
    result = {"run_id": args.run_id, "seed_batch_id": final["batch_id"],
              "arms": summary, "comparison": None}
    if args.champion:
        result["comparison"] = asdict(compare_arms(final, "candidate", "champion"))
    with ledger._locked() as handle:
        batches, _, _ = ledger._read(handle)
        if not batches[final["batch_id"]]:
            ledger._append(handle, {"event": "commit", "batch_id": final["batch_id"]})
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    rows = [{"run_id": args.run_id, "arm": row["matchup"], "opponent": args.opponent,
             "games": row["games"], "wins": row["wins"], "draws": row["draws"],
             "win_rate": row["wins"] / row["games"],
             "wilson_low": row["wilson_95"][0], "wilson_high": row["wilson_95"][1]}
            for row in summary]
    receipt = asyncio.run(qualia.table("catan-sequential-1v1-development", title="Sequential 1v1 development evaluations").write(
        rows, row_ids=[f"{args.run_id}:{row['arm']}" for row in rows]))
    print(json.dumps(result, indent=2), "\nTABLE", receipt, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--champion")
    parser.add_argument("--opponent", choices=("random", "value", "alphabeta"), required=True)
    parser.add_argument("--games", type=int, required=True, help="games per arm")
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--ledger", default="reports/used_seeds.txt")
    parser.add_argument("--journal", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
