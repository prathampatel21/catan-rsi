"""Reproduce the numeric-index constraint on a seeded, real initial decision.

Run from catan-rsi: PYTHONHASHSEED=0 HF_HOME=/home/user/hf-inference python llm/inference_protocol_check.py
Downloads tokenizers only, never model weights. Every game seed is ledgered.
"""
import argparse
import asyncio
import os
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    raise RuntimeError("Run with PYTHONHASHSEED=0")

from catanatron import Game, RandomPlayer
from catanatron.models.player import Color
from huggingface_hub import model_info
from transformers import AutoTokenizer
from inference_serializer import make_prompt, numeric_continuations, serialize_state

SEED = 2000002
MODELS = [("Qwen/Qwen3-4B-Instruct-2507", False, "cdbee75f17c01a7cc42f958dc650907174af0554"),
          ("Qwen/Qwen3-1.7B", True, "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")]
LEDGER = Path(__file__).resolve().parents[1] / "reports/inference_used_seeds.txt"


def privacy_check(game):
    """Swap hidden opponent cards while preserving publicly visible totals."""
    state = game.state
    actor = state.current_color()
    opponent = next(c for c in state.colors if c != actor)
    prefix = f"P{state.color_to_index[opponent]}"
    keys = [f"{prefix}_WOOD_IN_HAND", f"{prefix}_BRICK_IN_HAND",
            f"{prefix}_KNIGHT_IN_HAND", f"{prefix}_MONOPOLY_IN_HAND",
            f"{prefix}_ACTUAL_VICTORY_POINTS"]
    old = {k: state.player_state[k] for k in keys}
    try:
        state.player_state.update({keys[0]: 2, keys[1]: 1, keys[2]: 1, keys[3]: 0, keys[4]: 5})
        first = serialize_state(game)
        state.player_state.update({keys[0]: 1, keys[1]: 2, keys[2]: 0, keys[3]: 1, keys[4]: 9})
        return first == serialize_state(game)
    finally:
        state.player_state.update(old)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-record", action="store_true", help="Verify without writing existing table rows")
    args = parser.parse_args()
    with LEDGER.open("a", encoding="utf-8") as ledger:
        ledger.write(f"{SEED} exact-tokenization-and-privacy-check\n")
    game = Game([RandomPlayer(c) for c in (Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE)], seed=SEED)
    legal_count = len(game.playable_actions)
    privacy_ok = privacy_check(game)
    assert privacy_ok, "private opponent information leaked"
    rows = []
    for model, small_model, revision in MODELS:
        tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        assert model_info(model, revision=revision).sha == revision
        prompt = make_prompt(game, tokenizer, small_model=small_model)
        prefix, choices, failures = numeric_continuations(tokenizer, prompt, legal_count)
        suffix10 = tokenizer.encode(prompt + "10", add_special_tokens=False)[len(prefix):]
        suffix1 = tokenizer.encode(prompt + "1", add_special_tokens=False)[len(prefix):]
        assert len(suffix10) > 1 and suffix10[0] == suffix1[0]
        rows.append({"model": model, "revision": revision, "seed": SEED,
                     "legal_actions": legal_count, "prompt_tokens": len(prefix),
                     "prompt_suffix": "Choice:", "index_1_token_ids": str(suffix1),
                     "index_10_token_ids": str(suffix10), "invalid_indices": len(failures),
                     "privacy_check_passed": privacy_ok,
                     "protocol": "chat template + Choice: + decimal index; no special tokens"})
        print(rows[-1], flush=True)
    if not args.no_record:
        import qualia
        table = qualia.table("catan-phase0-token-protocol", title="Exact numeric-index protocol check")
        receipt = await table.write(rows, row_ids=["qwen3-4b-seed-2000002", "qwen3-1.7b-seed-2000002"])
        await table.flush()
        print("TABLE RECEIPT", receipt, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
