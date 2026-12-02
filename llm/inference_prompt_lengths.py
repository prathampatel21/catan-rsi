"""Sample non-forced decisions from seeded random Catan games, without saving states.

Example: PYTHONHASHSEED=0 HF_HOME=/home/user/hf-inference python llm/inference_prompt_lengths.py --limit 1000 --seed-start 2000010
"""
import argparse
import asyncio
import os
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    raise RuntimeError("Run with PYTHONHASHSEED=0")

import numpy as np
from catanatron import Game, RandomPlayer
from catanatron.models.player import Color
from tqdm import tqdm
from transformers import AutoTokenizer
from inference_serializer import make_prompt

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
LEDGER = Path(__file__).resolve().parents[1] / "reports/inference_used_seeds.txt"


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--seed-start", type=int, default=2000010)
    parser.add_argument("--no-record", action="store_true")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    lengths, action_counts = [], []
    games = 0
    with tqdm(total=args.limit, desc="Non-forced states") as progress:
        while len(lengths) < args.limit and games < 25:
            seed = args.seed_start + games
            with LEDGER.open("a", encoding="utf-8") as ledger:
                ledger.write(f"{seed} prompt-length-sampling-limit-{args.limit}\n")
            game = Game([RandomPlayer(c) for c in (Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE)], seed=seed)
            games += 1
            for _ in range(5000):
                if game.winning_color() is not None or len(lengths) >= args.limit:
                    break
                actions = game.playable_actions
                if len(actions) > 1:
                    prompt = make_prompt(game, tokenizer)
                    lengths.append(len(tokenizer.encode(prompt, add_special_tokens=False)))
                    action_counts.append(len(actions))
                    progress.update(1)
                game.execute(game.state.random.choice(actions))
    row = {"model": MODEL, "seed_start": args.seed_start, "games_started": games,
           "sampled_nonforced_decisions": len(lengths), "p50_prompt_tokens": float(np.percentile(lengths, 50)),
           "p99_prompt_tokens": float(np.percentile(lengths, 99)), "max_prompt_tokens": max(lengths),
           "decisions_with_over_10_actions": sum(n > 10 for n in action_counts),
           "max_legal_actions": max(action_counts), "sampling": "sequential random-policy trajectories, non-forced decisions"}
    print("PROMPT SUMMARY", row, flush=True)
    if not args.no_record:
        import qualia
        table = qualia.table("catan-phase0-prompt-lengths", title="Prompt lengths in random Catan trajectories")
        receipt = await table.write([row], row_ids=[f"qwen3-4b-{args.seed_start}-{args.limit}"])
        await table.flush()
        print("TABLE RECEIPT", receipt, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
