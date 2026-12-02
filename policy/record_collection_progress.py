"""Capture the latest collector progress from its stdout log."""
import argparse
import asyncio
from pathlib import Path
import re

import qualia


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log")
    parser.add_argument("--table", default="catan-redacted-bc-progress")
    parser.add_argument("--row-prefix", default="progress")
    args = parser.parse_args()
    text = Path(args.log).read_text()
    rows = re.findall(r"(\d+)/(\d+) games, (\d+) decisions, (\d+)s", text)
    if not rows:
        raise ValueError("no collection progress records")
    games, target, decisions, seconds = map(int, rows[-1])
    record = {"games": games, "target_games": target, "decisions": decisions,
              "elapsed_seconds": float(seconds), "source": args.log}
    receipt = asyncio.run(qualia.table(args.table).write(
        [record], row_ids=[f"{args.row_prefix}-{games}"]))
    print(record, receipt)


if __name__ == "__main__":
    main()
