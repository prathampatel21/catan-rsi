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
