# Genealogy log

One row per generation. A generation is kept only if the dev gate
(400 seeded games vs fixed mix) improves win rate by >= 4 points
over the current champion. Otherwise the change is reverted and
logged as rejected.

| gen | parent | change (one per row) | dev opponent | dev win rate | decision | notes |
|-----|--------|----------------------|--------------|--------------|----------|-------|
| v0 | - | initial hand-written weights | weighted x3 | 33.25% (400g) | champion | baseline |
| v1 | v0 | BUILD_SETTLEMENT 80 -> 110 (expand faster) | weighted x3 | 38.5% (400g) first run; 34.75% rerun, same seeds | rejected | One change, picked before running. First run beat the gate (+5.75 vs the first v0 rerun, 131/400 = 32.75%), but the harness is not deterministic and a rerun gave 34.75%. On seeds 200000+: v1 35.5% vs v0 34.0%. Mean gain about 3 points, under the 4-point gate. Reverted. |

Note: v0 reruns on seeds 100000-100399 gave 133, 131 and 135 wins out of 400. Treat differences under about 4 points as noise. Raw numbers: reports/gen1_results.json.
