# LLM run data and checkpoint manifest

Status: stopped during Phase 0 because the requested single-forward decimal-index scoring protocol failed on a real state. See `cost_calibration.md` and `inference_calibration.md`.

- Simulator source: `https://github.com/bcollazo/catanatron`, revision `ecf931181b9a65bb4116a2153fb78c16f1438e00`, package version 3.3.0.
- Tokenizer revisions: Qwen/Qwen3-4B-Instruct-2507 `cdbee75f17c01a7cc42f958dc650907174af0554` and Qwen/Qwen3-1.7B `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
- Calibration observations: real simulated game states and bot games only; no training dataset was created or committed. Per-game game records are local, uncommitted artifacts. Aggregated bot outcomes are in `simulator_calibration.json`.
- Teacher data, SFT data, DAgger data, rollout data: none created.
- Model checkpoint: none. Model weights were not downloaded. Adapter checkpoint: none.
- Evaluation: Phase 0 bot comparison only. No model-vs-bot evaluation, dev gate, final champion or sealed evaluation was run. No sealed seeds were generated.
- Seed history: `used_seeds.txt` reserves all seeds identified in the historical baseline summaries and calibration logs; detailed uses are in `simulator_used_seeds.txt` and `inference_used_seeds.txt`. Existing calibration reproducers write to the latter two logs rather than enforcing the common ledger; synchronize after reproduction before allocating fresh seeds.
