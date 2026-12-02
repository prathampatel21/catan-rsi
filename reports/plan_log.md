# LLM run plan and constraints

Started 2026-12-01 (America/New_York). The governing experiment is the user's LLM-specific request, not the older experiment in `v1_qualia_prompt.md`.

## Budget and deadline

- Spend only existing free credits; do not upgrade or purchase credits.
- Absolute GPU cutoff: 2026-12-02 12:30 EST. Reserve 1.5 GPU-hours for final evaluation; target final completion by 11:30 EST.
- Phase targets: calibration by December 1, 20:15 EST; teacher data until 21:30; SFT by midnight; DAgger by 03:00; rollout rounds until 09:30 on December 2.
- Write an estimated resource plan here before any job estimated to take more than three GPU-hours.
- L4 on-demand listed maximum at allocation: $1.16/hour. This is a rate, not measured credit consumption; credit balance before and after a ten-minute job is still to be measured if account usage is accessible.

## Reproducibility and safety gates

- Install the GitHub Catanatron source and record the exact commit and installed version. Set `PYTHONHASHSEED=0` for every launched script. Check seed 5 in independent processes before running any comparison; custom players must not use the global random module.
- Keep a ledger of every game seed, including smoke tests; never generate sealed seeds before final freeze. Make paired gate comparisons on the same seeds and seats. Candidate acceptance requires a positive paired difference and a one-sided p-value below 0.10.
- The actor must choose among numbered legal moves in one forward pass; forced moves bypass the model. Measure real-game batching. If the 4B model is below 50 non-forced decisions/s, test the smaller model; stop and recommend a small-MLP PPO alternative if it is also below the threshold.
- Store new code under `llm/` and reports under `reports/`; never change `harness/run_batch.py` or `players/evolving_player.py`. Commit only permitted code and reports, with final adapters under 100 MB as the sole allowed model weights. Do not commit datasets or credentials. Push only `llm-run`.

## Phase 0 status

Calibration stopped on an exact numeric-index tokenization incompatibility. See `cost_calibration.md` and `inference_calibration.md`. The bot comparison is complete and recorded in `simulator_calibration.json`; `llm_data_manifest.md` records that there is no teacher data, model checkpoint, gate or sealed evaluation, and `genealogy.md` records the stopped LLM candidate. No throughput-based kill decision was made because valid protocol throughput was not measured.

## Numeric-policy fallback, started December 1, 2026

The current request supersedes the LLM-specific action encoding, paired gate and phase times above. This is a small neural policy, not LLM post-training. New implementation goes under `policy/`, results under `reports/`, and only checkpoints under 50 MB may be committed; never commit datasets. Keep `harness/run_batch.py`, `players/evolving_player.py` and `llm/eval_stats.py` unchanged. Use Catanatron GitHub revision `ecf931181b9a65bb4116a2153fb78c16f1438e00` and `PYTHONHASHSEED=0` for every script.

- Validate fixed-index legal-action mapping, public-only features and 1,000 real states before collecting teacher data. Reserve every game seed through `llm/eval_stats.py` before starting it; never reuse seeds, including across evaluation arms.
- Run game generation and rollouts on the free workspace CPU. Use a GPU for neural-network training only if feasible within the user's free credits and cutoff. An allocated GPU is billed while running, including while idle, until automatically stopped after its idle timeout; actual charges must not be inferred from the listed rate. Do not request a paid CPU node unless necessary and within the free-credit constraint.
- Targets: Phase 0 by December 1, 20:45 EST; teacher data by 22:00; behavior cloning by 23:00; DAgger by December 2, 03:00; rollout rounds stop by 09:30; final target 11:30. Absolute compute cutoff 12:30 EST; preserve 1.5 hours for final evaluation. Measure real throughput and revise scope rather than pretending an infeasible workload completed.
- Each gate compares candidate and champion using distinct fresh seeds with a one-sided pooled two-proportion z-test, accepting only a positive win-rate difference and p < 0.10. Reserve the separate 1,000-game test sets and sealed final arms in the same ledger without cross-arm seed reuse. Generate final seeds with `secrets` only at final freeze. Enforce exactly-once execution separately from seed reservation.
- Every phase must record reproducible code, an honest data manifest, checkpoint identifier or explicit absence, evaluation JSON where available, and a genealogy entry; commit and push only allowed artifacts to `llm-run`.
- Before any job estimated over three GPU-hours, add its estimate here before launching it. The total available credits and any prior charge are not directly measurable from these scripts.
- The initial policy unit tests explicitly used PyTorch seeds 8, 12 and 42 before these were registered; those seeds are now reserved in the shared ledger. Whether any initial test rerun reused one is not established. Subsequent tests and training must reserve new seeds before setting any RNG seed; `PYTHONHASHSEED=0` remains the required fixed process setting.

### Interrupted status, December 1, 19:54 EST

The sampled generated-action codec and privacy checks completed, but the teacher-coverage, player-integration and data-collection agents were paused before their tasks finished. Downstream throughput and training tasks remain blocked. At interruption, the fallback code, reports and updated seed ledger were uncommitted and `llm-run` was last pushed at `cb4d1d7`. The ten seeds reserved for the planned GPU throughput check remain assigned to that check and must not be allocated to another purpose. No trained policy or sealed evaluation is available.

### Independent evaluation preparation, December 1, after 22:00 EST

The bot-only evaluation runner and unpaired test were prepared without touching the paused agents' files. Small real-game smoke checks cover two- and four-player built-in bots; no neural checkpoint or sealed evaluation was run. See `policy_evaluation_progress.md`. The teacher-data cutoff has passed without an available teacher dataset, so the requested behavior-cloning phase cannot start from the missing data. The incomplete feature, player and data tasks remain assigned to the paused agents; do not bypass or replay them. Per-game smoke outcomes are local and excluded from commits under the no-datasets rule.
