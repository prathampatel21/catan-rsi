"""Generate and verify the calibration report from saved game records and table."""
import asyncio
import json
import os
from pathlib import Path
import statistics
import qualia

if os.environ.get('PYTHONHASHSEED') != '0':
    raise SystemExit('PYTHONHASHSEED=0 is required')
ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
TABLE_ID = 'C-3e6b707c4292'

async def main():
    environment = json.loads((REPORTS / 'simulator_environment.json').read_text())
    deterministic = json.loads((REPORTS / 'simulator_determinism.json').read_text())
    search_path = REPORTS / 'simulator_determinism_alphabeta_value.json'
    search_test = json.loads(search_path.read_text()) if search_path.exists() else None
    assert deterministic['match'] and (search_test is None or search_test['match'])
    with (REPORTS / 'simulator_games.jsonl').open() as handle:
        games = [json.loads(line) for line in handle]
    assert len({(g['bot_a'], g['bot_b'], g['index']) for g in games}) == len(games)
    ledger = (REPORTS / 'simulator_used_seeds.txt').read_text()
    assert all(f"{game['seed']}\tcomparison:{game['bot_a']}-vs-{game['bot_b']}:game-{game['index']}\n" in ledger for game in games)
    snapshot = await qualia.table('catan-phase0-bot-pairs').read()
    table_rows = snapshot['rows']
    print('snapshot:', json.dumps(snapshot, default=str), flush=True)
    pairs = {}
    for game in games:
        pairs.setdefault((game['bot_a'], game['bot_b']), []).append(game)
    rows = []
    for (a, b), group in sorted(pairs.items()):
        rows.append({'bot_a': a, 'bot_b': b, 'games': len(group),
                     'wins_a': sum(g['winner'] == 'a' for g in group),
                     'wins_b': sum(g['winner'] == 'b' for g in group),
                     'draws': sum(g['winner'] is None for g in group),
                     'mean_seconds_per_game': statistics.mean(g['seconds'] for g in group),
                     'seeds_start': min(g['seed'] for g in group),
                     'seeds_end': max(g['seed'] for g in group)})
    recorded = {(r['bot_a'], r['bot_b']): r for r in table_rows}
    for row in rows:
        if row['games'] == 100:
            table_row = recorded[(row['bot_a'], row['bot_b'])]
            for field in ('games', 'wins_a', 'wins_b', 'seeds_start'):
                assert row[field] == table_row[field], (row, table_row, field)
            assert abs(row['mean_seconds_per_game'] - table_row['mean_seconds_per_game']) < 1e-9
        else:
            assert (row['bot_a'], row['bot_b']) not in recorded
    (REPORTS / 'simulator_calibration.json').write_text(json.dumps({'environment': environment, 'results': rows, 'table_id': TABLE_ID}, indent=2) + '\n')
    lines = ['# Catanatron 1v1 bot calibration', '',
             'In these two-player games, the value-function and alpha-beta bots each won every game against random, weighted-random, and victory-point opponents. Alpha-beta won 53 of 100 games against the value-function bot, which does not establish a clear advantage between them at this sample size. [[claim:C-86e9b1efddec]]', '',
             'Each pairing uses 100 games with the two specified built-in bots. The reported win count is per player; a game is counted as a draw if it reaches the simulator turn limit without a winner. Games use distinct consecutive seeds per pairing and alternate which bot is assigned red versus blue; the engine randomizes player seating. Mean seconds is total in-game wall time divided by games, with two games running concurrently. Results do not estimate four-player strength.', '',
             f"Simulator: GitHub bcollazo/catanatron revision `{environment['git_revision']}`, installed Catanatron {environment['packages']['catanatron']}; Python {environment['python']}, NetworkX {environment['packages']['networkx']}, Click {environment['packages']['click']}, Rich {environment['packages']['rich']}, `PYTHONHASHSEED=0`. The repository README describes Catanatron 3.2.1, so these results use a different engine version.", '',
             'The engine initializes a `random.Random(seed)` instance shared by game state and the five evaluated bots; hash randomization was fixed before Python startup. Independent seed-5 processes for random versus weighted produced identical winner, turn count, action count and full action-record digest. [[claim:C-4c31a059651e]] State copies share the game RNG, so simulations that consume randomness can advance the original stream; equal seeds do not ensure paired random events across differing strategies. [[claim:C-0d553790cb09]]', '',
             'AlphaBeta uses a 20-second wall-clock limit for each search decision, so reproducibility can depend on load if the limit is reached. ' + ('A second independent-process seed-5 check for AlphaBeta versus value matched those same fields. [[claim:C-bf32f15e034f]]' if search_test and search_test['match'] else 'AlphaBeta was not separately checked.'), '',
             '| Bot A | Bot B | Games | A wins | B wins | Draws | Mean s/game | Seed range |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for r in rows:
        lines.append(f"| {r['bot_a']} | {r['bot_b']} | {r['games']} | {r['wins_a']} | {r['wins_b']} | {r['draws']} | {r['mean_seconds_per_game']:.3f} | {r['seeds_start']}–{r['seeds_end']} |")
    lines += ['', f'Table: One-on-one game outcomes and elapsed times. Completed 100-game pairings are recorded in the shared comparison table. [[claim:{TABLE_ID}]]', '',
              'All attempted seeds, including the independent-process and timing pilots, are listed with use labels in `simulator_used_seeds.txt`. Individual game records and timing pilots are in the adjacent JSON files. The confidence of a win-rate estimate is limited by the 100-game sample and the particular seed range.', '']
    (REPORTS / 'simulator_calibration.md').write_text('\n'.join(lines))
    print(f'Wrote report with {len(games)} games in {len(rows)} pairings; table rows: {len(table_rows)}', flush=True)

if __name__ == '__main__':
    asyncio.run(main())
