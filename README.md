# catan-rsi: a self-improving Settlers of Catan player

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
- Gains are evolutionary search over strategy code, verified by game results.
  No gradient training happens; the curve is "win rate across self-modified
  generations", not a learning curve.
- Catan has dice variance: that is why batches are 400 games and the final
  evaluation uses seeds that are generated only at final-freeze time and are
  never published here.

## Baseline (generation v0, 2026-12-01)
- vs weighted x3, 400 games: 33.25% win rate (avg 6.8 VP)
- vs vp x3, 200 games: 32.5% (avg 6.68 VP)
- vs random x3, 400 games: 61.5% (avg 8.36 VP)
- Full JSON in reports/baseline_*.json. Random seat win rate is 25%.
