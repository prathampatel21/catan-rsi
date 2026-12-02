"""Launch frozen, fresh-seed 1v1 final evaluation at 10 AM Eastern or later.

The four required policy arms run first, followed by the previously requested
ValueFunction-versus-AlphaBeta reference. Started games are never replayed.
"""
import argparse
import asyncio
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import qualia
from llm.eval_stats import SeedLedger, wilson_95
from policy.eval_runner import RunJournal, _require_environment, run_sealed_game
from policy.eval_stats import SealedManifest


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _worker_init():
    import torch
    torch.set_num_threads(1)


def _execute(manifest_path, ledger_path, journal_path, arm, index, artifact):
    ledger = SeedLedger(ledger_path)
    manifest = SealedManifest(manifest_path, ledger)
    journal = RunJournal(journal_path)
    if arm == "reference":
        focal, opponent = "value", "alphabeta"
    else:
        focal, opponent = "policy", arm.split("|", 1)[1]
    return run_sealed_game(manifest, journal, arm, index, focal, opponent,
                           artifact=artifact, champion_frozen=True, final_evaluation_launched=True)


def _publish(plan, completed, run_id, output):
    rows = []
    for arm in plan["arms"]:
        games = [completed[(arm, i)] for i in range(plan["games_per_arm"])
                 if (arm, i) in completed]
        if not games:
            continue
        wins = sum(games)
        interval = wilson_95(wins, len(games))
        rows.append({"run_id": run_id, "arm": arm, "games": len(games), "wins": wins,
                     "win_rate": wins / len(games), "wilson_low": interval[0],
                     "wilson_high": interval[1], "complete": len(games) == plan["games_per_arm"]})
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps({"run_id": run_id, "arms": rows}, indent=2) + "\n")
    if rows:
        receipt = asyncio.run(qualia.table("catan-sequential-1v1-final", title="Sealed 1v1 final evaluation").write(
            rows, row_ids=[f"{run_id}:{row['arm']}:{row['games']}" for row in rows]))
        print("FINAL TABLE", receipt, flush=True)
    print(json.dumps({"run_id": run_id, "arms": rows}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--v1", required=True)
    parser.add_argument("--champion", required=True)
    parser.add_argument("--reference", required=True, help="frozen ValueFunction source file")
    parser.add_argument("--games", type=int, default=1000, help="games per arm")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ledger", default="reports/used_seeds.txt")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--journal-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    now = datetime.now(ZoneInfo("America/New_York"))
    if (now.year, now.month, now.day, now.hour) < (2026, 12, 2, 10):
        raise RuntimeError("sealed final cannot launch before 10 AM Eastern on December 2")
    _require_environment(final=True)
    if args.games <= 0 or args.games % 2 or args.workers <= 0:
        raise ValueError("games must be positive and even; workers must be positive")
    ledger = SeedLedger(args.ledger)
    manifest = SealedManifest(args.manifest, ledger)
    hashes = {"v1": _hash(args.v1), "champion": _hash(args.champion),
              "reference": _hash(args.reference)}
    if not Path(args.manifest).exists():
        manifest.initialize(["alphabeta", "value"], args.games,
                            opponent_player_counts={"alphabeta": 2, "value": 2},
                            reference_player_count=2, v1_sha256=hashes["v1"],
                            champion_sha256=hashes["champion"], reference_sha256=hashes["reference"],
                            champion_frozen=True)
    plan, _, claims, completed = manifest.snapshot()
    if plan["hashes"] != hashes or plan["games_per_arm"] != args.games:
        raise ValueError("the existing final manifest differs from the frozen inputs")
    if claims - completed.keys():
        raise RuntimeError("final manifest contains unresolved claims; never replay them")
    manifest.allocate(champion_frozen=True, final_evaluation_launched=True)
    Path(args.journal_dir).mkdir(parents=True, exist_ok=True)
    paths = {}
    for arm in plan["arms"]:
        name = arm.replace("|", "-")
        path = str(Path(args.journal_dir) / f"{name}.json")
        RunJournal(path).initialize()
        paths[arm] = path
    jobs = iter((arm, index) for arm in plan["arms"] for index in range(args.games)
                if (arm, index) not in completed)
    active = {}
    count, total, error = len(completed), args.games * len(plan["arms"]), None
    try:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
            def submit_next():
                try:
                    arm, index = next(jobs)
                except StopIteration:
                    return False
                _require_environment(final=True)
                artifact = args.reference if arm == "reference" else (args.v1 if arm.startswith("v1|") else args.champion)
                active[pool.submit(_execute, args.manifest, args.ledger, paths[arm], arm, index, artifact)] = (arm, index)
                return True

            for _ in range(args.workers):
                if not submit_next():
                    break
            while active:
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    arm, index = active.pop(future)
                    try:
                        future.result()
                        count += 1
                        if count % 25 == 0 or count == total:
                            print(f"{args.run_id}: {count}/{total} final games, last {arm}", flush=True)
                    except Exception as exc:
                        error = error or exc
                if error is None:
                    for _ in range(len(done)):
                        if not submit_next():
                            break
        if error is not None:
            raise RuntimeError("a final game failed; inspect the sealed journal, never replay it") from error
        manifest.finalize()
    finally:
        plan, _, _, completed = manifest.snapshot()
        _publish(plan, completed, args.run_id, args.output)


if __name__ == "__main__":
    main()
