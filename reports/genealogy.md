# Genealogy log

One row per generation. A generation is kept only if the dev gate
(400 seeded games vs fixed mix) improves win rate by >= 4 points
over the current champion. Otherwise the change is reverted and
logged as rejected.

| gen | parent | change (one per row) | dev opponent | dev win rate | decision | notes |
|-----|--------|----------------------|--------------|--------------|----------|-------|
| v0 | - | initial hand-written weights | weighted x3 | 33.25% (400g) | champion | baseline |
