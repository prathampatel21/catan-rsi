---
qualia: writeup
---

# Neural-policy evaluation preparation

The evaluation runner completed small two-player and four-player smoke games using built-in bots, including value-function and alpha-beta opponents. These runs test the runner and seat handling; they do not test a neural checkpoint or establish policy strength. [[claim:C-cbcb5063e6b2]] The runner reserves distinct development seeds through the shared ledger before games and uses a one-sided two-proportion test for independent candidate and champion seeds.

The sealed-evaluation code requires an explicitly frozen plan, distinct secret seeds for every arm, and a journaled claim before each game. Its sealed path has only been unit-tested; no actual final seeds or sealed games have been generated. A claimed game interrupted before its outcome is saved cannot be replayed automatically, and the code does not prevent a caller from bypassing its journal. Neural-checkpoint integration and a complete 1,000-game evaluation remain untested.

A separate set of deterministic unit tests checked the reference masked-loss calculation, including illegal-action gradients and forced actions. These checks passed, but no trainer or model was exercised. [[claim:C-074d6d2d6688]] A standalone shard validator was tested on temporary fixtures for schema mismatches, invalid labels, forced actions, duplicated game identifiers and train/validation separation; no actual teacher shards were available to validate. [[claim:C-caa3812d2db2]] An optimizer-free batch-metrics component passed deterministic checks for masked loss, legal accuracy and sample-weighted aggregation; it has not been integrated into a trainer. [[claim:C-5f137233fd63]]

The data and policy agents remain paused, and their dependent tasks remain blocked. No teacher dataset or trained checkpoint is available, and the teacher-data deadline has passed. The per-game smoke journal remains a local, uncommitted artifact; the aggregate smoke measurements are recorded in the workspace table. [[claim:C-6961d82acc59]]
