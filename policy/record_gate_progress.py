"""Record journal completion counts without inspecting interim win rates."""
import argparse
import asyncio
import qualia
from policy.eval_runner import RunJournal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("journal")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    run = RunJournal(args.journal).snapshot(args.run_id)
    counts = {name: sum(g["arm"] == name and g["state"] == "completed" for g in run["games"])
              for name in ("candidate", "champion")}
    total = sum(counts.values())
    record = {"run_id": args.run_id, "completed_candidate": counts["candidate"],
              "completed_champion": counts["champion"], "completed_total": total,
              "target_total": len(run["games"])}
    receipt = asyncio.run(qualia.table("catan-sequential-gate-progress", title="AlphaBeta gate progress").write(
        [record], row_ids=[f"{args.run_id}-{total}"]))
    print("GATE PROGRESS", record, "TABLE", receipt, flush=True)


if __name__ == "__main__":
    main()
