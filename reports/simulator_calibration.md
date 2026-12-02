# Catanatron 1v1 bot calibration

In these two-player games, the value-function and alpha-beta bots each won every game against random, weighted-random, and victory-point opponents. Alpha-beta won 53 of 100 games against the value-function bot, which does not establish a clear advantage between them at this sample size. [[claim:C-86e9b1efddec]]

Each pairing uses 100 games with the two specified built-in bots. The reported win count is per player; a game is counted as a draw if it reaches the simulator turn limit without a winner. Games use distinct consecutive seeds per pairing and alternate which bot is assigned red versus blue; the engine randomizes player seating. Mean seconds is total in-game wall time divided by games, with two games running concurrently. Results do not estimate four-player strength.

Simulator: GitHub bcollazo/catanatron revision `ecf931181b9a65bb4116a2153fb78c16f1438e00`, installed Catanatron 3.3.0; Python 3.12.15, NetworkX 3.7, Click 8.5.1, Rich 15.0.0, `PYTHONHASHSEED=0`. The repository README describes Catanatron 3.2.1, so these results use a different engine version.

The engine initializes a `random.Random(seed)` instance shared by game state and the five evaluated bots; hash randomization was fixed before Python startup. Independent seed-5 processes for random versus weighted produced identical winner, turn count, action count and full action-record digest. [[claim:C-4c31a059651e]] State copies share the game RNG, so simulations that consume randomness can advance the original stream; equal seeds do not ensure paired random events across differing strategies. [[claim:C-0d553790cb09]]

AlphaBeta uses a 20-second wall-clock limit for each search decision, so reproducibility can depend on load if the limit is reached. A second independent-process seed-5 check for AlphaBeta versus value matched those same fields. [[claim:C-bf32f15e034f]]

| Bot A | Bot B | Games | A wins | B wins | Draws | Mean s/game | Seed range |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| random | alphabeta | 100 | 0 | 100 | 0 | 1.134 | 3000300–3000399 |
| random | value | 100 | 0 | 100 | 0 | 0.139 | 3000200–3000299 |
| random | vp | 100 | 32 | 67 | 1 | 0.094 | 3000100–3000199 |
| random | weighted | 100 | 37 | 63 | 0 | 0.018 | 3000000–3000099 |
| value | alphabeta | 100 | 47 | 53 | 0 | 1.498 | 3000900–3000999 |
| vp | alphabeta | 100 | 0 | 100 | 0 | 1.098 | 3000800–3000899 |
| vp | value | 100 | 0 | 100 | 0 | 0.162 | 3000700–3000799 |
| weighted | alphabeta | 100 | 0 | 100 | 0 | 1.139 | 3000600–3000699 |
| weighted | value | 100 | 0 | 100 | 0 | 0.144 | 3000500–3000599 |
| weighted | vp | 100 | 52 | 48 | 0 | 0.081 | 3000400–3000499 |

Table: One-on-one game outcomes and elapsed times. Completed 100-game pairings are recorded in the shared comparison table. [[claim:C-3e6b707c4292]]

All attempted seeds, including the independent-process and timing pilots, are listed with use labels in `simulator_used_seeds.txt`. Per-game records and timing pilots are local run artifacts and are not committed to the branch, in keeping with the no-datasets rule. The confidence of a win-rate estimate is limited by the 100-game sample and the particular seed range.
