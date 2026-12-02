---
qualia: writeup
---

# Catan LLM inference calibration

## Decision

The requested single-forward-pass protocol cannot score every decimal-numbered legal action in the tested opening decision using either tested Qwen tokenizer. [[claim:C-054640a661d3]] No end-to-end model throughput was measured, so this is a protocol feasibility result, not evidence that either model falls below the 50 decisions/second gate.

## Exact counterexample

Using Catanatron GitHub commit `ecf931181b9a65bb4116a2153fb78c16f1438e00` (package version 3.3.0), the opening state for seed `2000002` has 54 legal actions numbered 0–53. [[claim:C-862590a42487]] The serializer presents the acting player's own cards, public board and public player summaries, and the numbered legal actions; it excludes opponent card identities and hidden victory points. In a targeted privacy check, changing an opponent's hidden resource composition, development-card identities and actual victory points while preserving public card totals left the serialized prompt unchanged. This check covers those fields only. [[claim:C-862590a42487]]

The test tokenizes the complete chat-template prompt ending in `Choice:`, followed immediately by each decimal index, and verifies that the complete prompt's token IDs remain an exact prefix of the combined encoding. For both models, index `1` continues with `[16]`, while index `10` continues with `[16, 15]`; 44 of the 54 legal indices in this state require more than one continuation token. A single next-token logit for `[16]` cannot distinguish the complete answer `1` from the start of `10`. [[claim:C-862590a42487]]

| Tokenizer | Hub revision | Prompt tokens | Multi-token legal indices |
| --- | --- | ---: | ---: |
| Qwen/Qwen3-4B-Instruct-2507 | `cdbee75f17c01a7cc42f958dc650907174af0554` | 2,104 | 44 / 54 |
| Qwen/Qwen3-1.7B, non-thinking template | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | 2,108 | 44 / 54 |

Table: Exact continuation-token test on the same opening decision. [[claim:C-862590a42487]]

## Prompt lengths

For 1,000 sequential non-forced decisions sampled from three seeded games using uniformly random legal actions, the 4B tokenizer's prompt-length median was 2,085 tokens, the 99th percentile was 2,793, and the maximum was 2,884; 237 decisions offered more than ten legal actions. [[claim:C-cc7873903ff2]] These are correlated observations from random-policy trajectories, not a representative distribution of a trained policy; indices were checked exactly in the opening counterexample, not in every sampled prompt.

## Unmeasured quantities and next decision

The allocated device was an NVIDIA L4 with 23,034 MiB total GPU memory, as reported by `nvidia-smi`. [[claim:C-33aa18e61a54]] Model weights were not downloaded and GPU throughput was not tested after the protocol failed. Multi-job concurrency and actual credit-rate were not measured. A valid decisions-per-second number for the required full-action protocol is therefore unavailable, as are a 10-minute credit-rate measurement and before/after account-credit values. The specified 50 decisions/second fallback condition was not evaluated. A different scoring protocol would require authorization because multi-token continuation scoring or a different label scheme changes the one-forward numeric-index requirement.

## Reproduction

The engine was installed from the GitHub clone at the commit above. The Python environment used `transformers==4.57.6` and `torch==2.11.0+cu128`. The tokenizer revisions are pinned in the scripts. From the repository root, with dependencies installed:

```sh
PYTHONHASHSEED=0 HF_HOME=/home/user/hf-inference python llm/inference_protocol_check.py --no-record
PYTHONHASHSEED=0 HF_HOME=/home/user/hf-inference python llm/inference_prompt_lengths.py --limit 1000 --seed-start 2000010 --no-record
```

The `--no-record` option avoids writing duplicate evidence rows when reproducing. Both commands append their game seeds to `reports/inference_used_seeds.txt`. The original measurements completed in the GPU environment. After the scripts were changed to make the evidence client optional, an independent CPU replay did not start because installing its missing dependencies exceeded the three-minute setup limit; the revised scripts passed syntax compilation, but that replay remains unverified. No model weights or sampled states are stored in the repository. The implementation and the seed ledger are in `llm/inference_serializer.py`, `llm/inference_protocol_check.py`, `llm/inference_prompt_lengths.py`, and `reports/inference_used_seeds.txt`.
