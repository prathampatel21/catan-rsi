# catan-rsi: a self-improving Settlers of Catan player

Quickstart:

```bash
pip install catanatron==3.2.1
python3 harness/run_batch.py --games 400 --seed-start 100000 --opponent weighted --out reports/baseline.json
```

This reproduces the v0 baseline below (about 10 seconds on CPU; expect +/- 1-2 points of run-to-run noise, see Results).

An AI system that proposes modifications to its own strategy code, tests them
in seeded games against fixed baseline bots, and keeps only changes that
verifiably raise its win rate. The outer researcher (Qualia, or a human)
proposes changes; the harness is the incorruptible referee.

## The rules of the world (frozen)
- Engine: Catanatron 3.2.1 (pip, GPLv3 - this repo is GPLv3 too).
- Opponents: built-in bots - random, weighted (WeightedRandomPlayer),
  vp (VictoryPointPlayer, greedy).
- Scoring: `harness/run_batch.py`, seeded games, the evolving player rotates
  through all 4 seats to cancel first-player advantage. Wilson 95% CIs reported.
- Dev gate: 400 seeded games vs a fixed opponent mix, seeds 100000+.
  KEEP a change only if win rate improves by >= 4 points (noise threshold).
- Sealed final: 400 fresh seeds generated at final-freeze time (kept out of
  this repo), plus a different opponent mix, played EXACTLY ONCE at the end:
  final champion vs its generation-0 ancestor.

## The organism (mutable)
- `players/evolving_player.py` - strategy weights + scoring code.
  This is the ONLY file the researcher may change between generations.

## Honest framing
- "Best Catan player ever" here means: measurably stronger than the strongest
  freely available open-source bots we can run, under stated seeds and game
  counts. Not a claim about humans or an official world championship.
- On this four-player line, gains are evolutionary search over strategy code,
  verified by game results; no gradient training happens here. See below for
  the separate 1v1 neural-policy branch.
- Catan has dice variance: that is why batches are 400 games and the final
  evaluation uses seeds that are generated only at final-freeze time and are
  never published here.

## Baseline (generation v0, 2026-12-01)
- vs weighted x3, 400 games: 33.25% win rate (avg 6.8 VP)
- vs vp x3, 200 games: 32.5% (avg 6.68 VP)
- vs random x3, 400 games: 61.5% (avg 8.36 VP)
- Full JSON in reports/baseline_*.json. Random seat win rate is 25%.

## Results so far
- Reproducibility caveat: rerunning v0 on the same 400 seeds gave 133, 131 and 135 wins (32.75% to 33.75%). The harness is not fully deterministic, so same-seed numbers vary by a couple of points.
- Gen v1 (one change: BUILD_SETTLEMENT 80 -> 110): first dev run 38.5% (154/400) vs 32.75% (131/400) for the first v0 rerun, which passed the gate. A rerun of v1 on the same seeds gave 34.75%, and on seeds 200000+ v1 got 35.5% vs 34.0% for v0. Averaged, the gain is about 3 points, below the 4-point gate, so v1 is REJECTED and v0 stays champion. Details in reports/genealogy.md and reports/gen1_results.json.
- This is one round of hand-picked search on the four-player game, not a learning curve. No model training has happened on this line, and its sealed final evaluation is designed but not run. For the 1v1 neural-policy work, see the llm-run branch section below.

## The llm-run branch: 1v1 neural policies

The `llm-run` branch is a separate experiment line in this repo: a trained
neural policy for two-player Catan, plus an LLM-player feasibility study.

- Behavior cloning on 8,000 teacher games (432,305 training decisions) from
  the ValueFunction and AlphaBeta bots. Five input features were zeroed after
  they were found to leak the opponent's hidden hand; the unredacted data was
  quarantined and excluded.
- The selected checkpoint wins 200/200 vs Random, 35.5% vs ValueFunction and
  36.5% vs AlphaBeta in fresh-seed 1v1 dev games (400 per opponent, Wilson
  95% CIs in the branch reports). For reference, in 1v1 calibration those two
  bots each beat the stock random, weighted and VP bots 100-0.
- First DAgger round rejected by a 2,000-game-per-arm gate: candidate 33.8%
  vs champion 35.5%, one-sided p = 0.871. A second DAgger candidate is
  trained; its gate has not been run.
- The LLM-player line was halted before any training: the required
  single-forward scoring protocol cannot represent most numbered legal
  actions with the tested Qwen3 tokenizers (44 of 54 indices in a real
  opening state). See `llm/inference_calibration.md` on the branch.
- Same discipline as main: development gates on fresh seeds, results logged,
  sealed final not run.
