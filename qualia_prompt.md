PASTE-READY PROMPT FOR QUALIA (upload the catan-rsi repo first)

Phase 1 - research (1-2 credits worth, then STOP researching):
Research the state of the art in Settlers of Catan AI: Catanatron's strongest
bots and how they work, AlphaBeta/search players, value-function and MCTS
approaches, and any public results on Catan-playing agents. Write your findings
to reports/research.md as: (a) the 5-10 strategy ideas most likely to raise win
rate for a heuristic player, (b) what the strongest known open-source Catan
bots actually do. Do not start evolving yet.

Phase 2 - evolve the player:
You are the outer researcher in a self-modifying system. The uploaded repo
catan-rsi simulates 4-player Settlers of Catan games (engine: catanatron,
already installed via `pip install catanatron`). Your job is to make
players/evolving_player.py win as many games as possible by modifying ONLY
that file, one change per generation.

The loop, per generation:
1. Run the dev gate: `python3 harness/run_batch.py --games 400 --seed-start 100000 --opponent weighted --out reports/dev_genN.json` (~10 seconds).
2. Read reports/genealogy.md and recent results. Think about what the current
   champion is doing poorly (its avg victory points, the bot mix it faces).
3. Propose and apply ONE change to players/evolving_player.py: tune WEIGHTS,
   add a feature (you may read game state - board, hands, dev cards), or
   improve the scoring logic. Bump VERSION.
4. Re-run the identical dev gate. KEEP the change only if the win rate rises
   by >= 4 points over the current champion; otherwise REVERT the file and
   mark the generation rejected.
5. Append one row to reports/genealogy.md: gen, parent, change, dev opponent,
   dev win rate, decision, notes.

Hard rules:
- Never modify harness/run_batch.py, the opponents, or the seed ranges. Never
  touch the sealed final seeds (900000+). If the harness looks buggy, report
  it in genealogy.md instead of exploiting it.
- One change per generation. Identical dev gate every time so numbers compare.
- When win rate vs weighted exceeds 60%, switch the dev gate opponent to vp
  for the remaining generations.
- Stop after 15 generations, after 3 consecutive rejected generations, or when
  the compute credit balance reaches 5. Do not upgrade the plan or buy credits.

Deliverable: reports/genealogy.md complete, plus reports/final_report.md with
the generation table, the winning strategy explained, remaining weaknesses, and
limitations. Describe gains as "win rate across self-modified generations",
never as training or learning.
