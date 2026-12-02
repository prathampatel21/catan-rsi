---
qualia: writeup
---

# Sequential 1v1 policy experiment

## Current result

The initial neural policy passed its Random sanity check and won roughly one-third of fresh-seed games against each stronger built-in opponent. These are development evaluations; the final evaluation is reserved for the frozen policy and fresh sealed seeds. [[claim:C-cd08c10ea399]]

| Opponent      | Games | Wins | Win rate | 95% Wilson interval |
| ------------- | ----: | ---: | -------: | ------------------: |
| Random        | 200   | 200  | 100.0%   | 98.1%–100.0%        |
| ValueFunction | 400   | 142  | 35.5%    | 31.0%–40.3%         |
| AlphaBeta     | 400   | 146  | 36.5%    | 31.9%–41.3%         |

Table: Initial policy development games, using distinct seeds and balanced seats for each opponent. [[claim:C-cd08c10ea399]]

## Data and training

The policy is a masked neural classifier over the simulator's generated legal actions. Behavior cloning used 8,000 corrected teacher games, with 432,305 training decisions and 22,283 validation decisions split by game. [[claim:C-089676d3d422]] The selected v1 checkpoint came from epoch 4, where held-out teacher-action agreement was 80.3%; this is action agreement rather than game win rate. [[claim:C-7d8cc6be9e23]] Validation loss later increased while training loss fell, so the final epoch was not selected. [[claim:C-4a8a8512a4b3]]

Five bank-resource features are zeroed because those values together with the acting player's hand reconstructed the opponent's hidden resource composition in sampled 1v1 states. [[claim:C-c071b764bcec]] The revised observation passed targeted perturbation checks, which do not establish the absence of every possible side channel. [[claim:C-af15a70cf3f4]] The earlier unredacted collection was quarantined and excluded from training. [[claim:C-ffe46ede2b35]]

The original feature-order import constructed an unledgered setup game; the earlier setup seeds cannot be recovered. The revised frozen schema avoids that setup on the tested import path. [[claim:C-2948aa73d9a3]] A separate correction prevents a DAgger teacher-label query from advancing the live game's random generator in the tested state. [[claim:C-d41aefdca28e]]

## DAgger

The first DAgger collection used v1 to generate 3,000 games and recorded 187,560 teacher-labeled decisions. [[claim:C-a1adbef7adb5]] Against AlphaBeta, its candidate won 676 of 2,000 games (33.8%), while v1 won 710 of 2,000 games on disjoint seeds (35.5%). The one-sided pooled two-proportion test gave p = 0.871, so the candidate was rejected and v1 remained champion. [[claim:C-3a984ab5be07]] A candidate replaces the champion only when its win-rate difference is positive and this test has p < 0.10.

## Scope and limitations

All current results concern 1v1 games. The simulator's generated action list omits some otherwise accepted player-initiated domestic trade offers, so this policy cannot propose those offers through its legal-action mask. [[claim:C-f29c7b85f863]] Repeated development gates are selection steps; the sealed evaluation will use separately reserved seeds to assess the final selected checkpoint.
