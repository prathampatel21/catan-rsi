# Genealogy log

One row per generation. A generation is kept only if the dev gate
(400 seeded games vs fixed mix) improves win rate by >= 4 points
over the current champion. Otherwise the change is reverted and
logged as rejected.

| gen | parent | change (one per row) | dev opponent | dev win rate | decision | notes |
|-----|--------|----------------------|--------------|--------------|----------|-------|
| v0 | - | initial hand-written weights | weighted x3 | 33.25% (400g) | champion | baseline |

## Separate LLM run, 2026-12-01

| Generation | Parent | Model or checkpoint | Status | Evidence |
| --- | --- | --- | --- | --- |
| LLM base candidate | none | Qwen/Qwen3-4B-Instruct-2507, tokenizer tested; model weights not downloaded | Halted before training: decimal indices cannot all be represented by distinct single next-token logits in the tested state | `inference_calibration.md` |

No teacher-data generation, SFT, DAgger, rollout retraining, dev gate, final champion, adapter checkpoint or sealed final evaluation occurred in this LLM run. The earlier hand-written `v0` row belongs to the separate existing experiment and is not an LLM baseline.

## Separate sequential 1v1 neural-policy run

| Generation | Parent | Data or checkpoint | Status | Evidence |
| --- | --- | --- | --- | --- |
| BC collection | none | 8,000 corrected 1v1 teacher games; 432,305 training and 22,283 validation decisions | Validated | [[claim:C-089676d3d422]] |
| v1 | BC collection | `checkpoints/v1.pt`, epoch 4 selected by validation loss | Random sanity passed; 35.5% vs ValueFunction and 36.5% vs AlphaBeta in 400 fresh-seed games per opponent | [[claim:C-7d8cc6be9e23]] [[claim:C-cd08c10ea399]] |
| DAgger 1 | v1 | 3,000 v1-policy games labeled by teachers; candidate `checkpoints/dagger1.pt` | Rejected: 33.8% vs v1 35.5% against AlphaBeta, 2,000 fresh seeds per arm, one-sided p = 0.871 | [[claim:C-3a984ab5be07]] |
| DAgger 2 | v1 | 3,000 additional v1-policy games labeled by teachers; candidate `checkpoints/dagger2.pt` | Trained; 2,000-game-per-arm AlphaBeta gate running | [[claim:C-a1adbef7adb5]] [[claim:C-7d8cc6be9e23]] |

The validation split is by game seed. The earlier unredacted collection is quarantined and excluded from training. The existing hand-written and LLM rows above are separate experiments.
