---
qualia: writeup
---

# Catan LLM calibration: numeric-index protocol blocked

## Decision

Stop the LLM training campaign before teacher-data generation. In an actual initial game state with 54 legal moves, both requested Qwen tokenizers encode index `1` as `[16]` and index `10` as `[16, 15]`. Forty-four of the 54 decimal indices require multiple continuation tokens. The required one-forward-pass rule cannot assign a distinct single-token logit to every numbered legal move in this state. [[claim:C-054640a661d3]] The exact tokenizer revisions, prompt construction and reproducer are documented in `inference_calibration.md`.

This is a protocol-feasibility failure. No valid model inference throughput was measured, so the prescribed 50 decisions/second kill rule was not tested and neither model is known to fall below it. A one-token symbol code with a separately displayed numeric lookup, or a multi-token scoring method, would change the requested protocol and is not evaluated here.

## Simulator calibration

The experiment installed Catanatron 3.3.0 from GitHub commit `ecf931181b9a65bb4116a2153fb78c16f1438e00`. This follows the current request to use GitHub, but differs from the older repository README's PyPI version. Two seed-5 tests in separate processes, with `PYTHONHASHSEED=0`, matched on winner, turns, action count and action-record digest for random versus weighted-random and AlphaBeta versus value-function. These are checks on two matchups, not a guarantee of reproducibility for every game. [[claim:C-4c31a059651e]] [[claim:C-bf32f15e034f]]

Each pair of the five built-in bots played 100 one-on-one games. Value-function and AlphaBeta each won all 100 games against each of random, weighted-random and victory-point bots; AlphaBeta won 53 of 100 against value-function, which does not establish a clear advantage between those two. [[claim:C-86e9b1efddec]] The complete per-pair table, draw counts, timing, seat procedure and limitations are in `simulator_calibration.md` and `simulator_calibration.json`. These results do not establish four-player strength.

Game-state copies share the original game's seeded random generator. Simulated actions that consume randomness can advance the original stream, so matching seeds across strategies does not guarantee identical random events. [[claim:C-0d553790cb09]] AlphaBeta also has a wall-clock search limit, which can affect determinism when reached.

## Prompt length and compute

On 1,000 sequential non-forced decisions from three random-policy games, Qwen3-4B prompt lengths were median 2,085 and 99th percentile 2,793 tokens. [[claim:C-cc7873903ff2]] Rounding the latter up to a multiple of 64 gives a proposed sequence length of 2,816 tokens; this would still truncate longer examples and is not validated on a trained policy. No model training was launched.

The allocated NVIDIA L4 had 23,034 MiB of total GPU memory. [[claim:C-33aa18e61a54]] Multi-job GPU concurrency, valid game decisions per second, games per hour, and the ten-minute before/after credit consumption were not measured. The listed maximum L4 on-demand rate was $1.16/hour; this is not an observation of actual credits charged. No account-usage or total-credit-consumption figure is available from this run.

## Artifacts and resume boundary

- `llm_data_manifest.md` records the absence of a teacher dataset, trained checkpoint and sealed evaluation.
- `used_seeds.txt` is an append-only JSONL reservation ledger containing the known historical and calibration seeds. The source files `simulator_used_seeds.txt` and `inference_used_seeds.txt` retain per-use labels. Run `PYTHONHASHSEED=0 python llm/collect_seed_ledger.py` after a reproducer adds uses to those source files. Future training and evaluation launchers must reserve seeds through `llm/eval_stats.py`; the existing calibration scripts do not yet enforce the shared ledger themselves.
- `simulator_calibration.json` is the machine-readable bot evaluation; it is not a trained-model or sealed evaluation. `genealogy.md` records the halted LLM branch. No training dataset, model weights, adapter, or sealed seed batch was produced.
- Statistical utilities include a one-sided paired exact McNemar test and Wilson intervals, with unit tests. The one-final-batch reservation is not sufficient by itself to enforce exactly-once execution; a future evaluation runner must enforce that separately.

A resumed LLM campaign needs an explicitly revised legal-action encoding or scoring rule, followed by a fresh calibration and the originally requested throughput gate. No statement about improvement or AlphaBeta-beating performance is supported by this partial run.
