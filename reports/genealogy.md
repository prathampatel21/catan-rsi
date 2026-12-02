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
