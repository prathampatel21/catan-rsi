"""Recover computed gate-test results from a completed evaluation artifact."""
import argparse
import asyncio
import json
from pathlib import Path

import qualia


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result")
    args = parser.parse_args()
    result = json.loads(Path(args.result).read_text())
    comparison = result["comparison"]
    if comparison is None or comparison["reject"] != (comparison["difference"] > 0 and comparison["p_value"] < 0.10):
        raise ValueError("missing or inconsistent one-sided gate comparison")
    record = {"run_id": result["run_id"], "difference": float(comparison["difference"]),
              "p_value": float(comparison["p_value"]), "reject": comparison["reject"],
              "normal_approx_ok": comparison["normal_approx_ok"], "alpha": 0.10}
    receipt = asyncio.run(qualia.table("catan-sequential-gate-decisions", title="Sequential AlphaBeta gate decisions").write(
        [record], row_ids=[result["run_id"]]))
    print("GATE DECISION", record, "TABLE", receipt, flush=True)


if __name__ == "__main__":
    main()
