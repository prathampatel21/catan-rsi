"""Reproducible Catanatron 1v1 calibration; run with PYTHONHASHSEED=0.

Examples: python llm/simulator_calibration.py determinism
          python llm/simulator_calibration.py pilot
          python llm/simulator_calibration.py compare --workers 2
"""
import argparse
import asyncio
import concurrent.futures
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

if os.environ.get('PYTHONHASHSEED') != '0':
    raise SystemExit('PYTHONHASHSEED=0 must be set before starting Python')

from catanatron import Game, RandomPlayer
from catanatron.models.player import Color
from catanatron.players.weighted_random import WeightedRandomPlayer
from catanatron.players.search import VictoryPointPlayer
from catanatron.players.value import ValueFunctionPlayer
from catanatron.players.minimax import AlphaBetaPlayer

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
SEEDS = REPORTS / 'simulator_used_seeds.txt'
GAMES = REPORTS / 'simulator_games.jsonl'
BOTS = {'random': RandomPlayer, 'weighted': WeightedRandomPlayer,
        'vp': VictoryPointPlayer, 'value': ValueFunctionPlayer,
        'alphabeta': AlphaBetaPlayer}
PAIRS = list(itertools.combinations(BOTS, 2))
CUTOFF = 1796174100  # 2026-12-02 01:15 UTC (2026-12-01 20:15 EST)


def record_seed(seed, use):
    with SEEDS.open('a') as handle:
        handle.write(f'{seed}\t{use}\n')
        handle.flush()
        os.fsync(handle.fileno())


def play_game(a, b, seed, index):
    colors = (Color.RED, Color.BLUE) if index % 2 == 0 else (Color.BLUE, Color.RED)
    game = Game([BOTS[a](colors[0]), BOTS[b](colors[1])], seed=seed)
    start = time.perf_counter()
    winner = game.play()
    elapsed = time.perf_counter() - start
    trace = repr(game.state.action_records).encode('utf-8')
    return {'bot_a': a, 'bot_b': b, 'seed': seed, 'index': index,
            'winner': 'a' if winner == colors[0] else 'b' if winner == colors[1] else None,
            'turns': game.state.num_turns, 'actions': len(game.state.action_records),
            'trace_sha256': hashlib.sha256(trace).hexdigest(), 'seconds': elapsed}


def determinism(a='random', b='weighted'):
    results = []
    for index in range(2):
        record_seed(5, f'determinism:{a}-vs-{b}:independent-process:{index + 1}')
        command = [sys.executable, __file__, 'single', '--a', a, '--b', b, '--seed', '5']
        result = json.loads(subprocess.check_output(command, text=True))
        results.append(result)
    fields = ['winner', 'turns', 'actions', 'trace_sha256']
    matches = all(results[0][field] == results[1][field] for field in fields)
    output = {'seed': 5, 'match': matches, 'compared_fields': fields, 'runs': results}
    filename = 'simulator_determinism.json' if (a, b) == ('random', 'weighted') else f'simulator_determinism_{a}_{b}.json'
    (REPORTS / filename).write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(output, indent=2), flush=True)
    if not matches:
        raise SystemExit('Independent-process determinism check failed; comparisons stopped')


def pilot():
    rows = []
    for pair_index, (a, b) in enumerate(PAIRS):
        seed = 2900000 + pair_index
        record_seed(seed, f'pilot:{a}-vs-{b}')
        command = [sys.executable, __file__, 'single', '--a', a, '--b', b, '--seed', str(seed)]
        try:
            result = json.loads(subprocess.check_output(command, text=True, timeout=90))
            rows.append(result)
            print(f'pilot {a} vs {b}: {result["seconds"]:.2f}s', flush=True)
        except subprocess.TimeoutExpired:
            rows.append({'bot_a': a, 'bot_b': b, 'seed': seed, 'timeout_seconds': 90})
            print(f'pilot {a} vs {b}: exceeded 90s', flush=True)
        (REPORTS / 'simulator_pilot.json').write_text(json.dumps(rows, indent=2) + '\n')
        if time.time() >= CUTOFF:
            break


def existing_games():
    if not GAMES.exists():
        return {}
    with GAMES.open() as handle:
        return {(row['bot_a'], row['bot_b'], row['index']): row for row in map(json.loads, handle)}


def compare(workers, allowed):
    import qualia
    done = existing_games()
    todo = []
    for pair_index, (a, b) in enumerate(PAIRS):
        if allowed and f'{a}-{b}' not in allowed:
            continue
        for index in range(100):
            key = (a, b, index)
            if key not in done:
                todo.append((a, b, 3000000 + pair_index * 100 + index, index))
    table = qualia.table('catan-phase0-bot-pairs', title='Catan 1v1 bot matchups')
    print(f'{len(done)} existing completed games, {len(todo)} scheduled', flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {}
        while (todo or pending) and time.time() < CUTOFF:
            while todo and len(pending) < workers and time.time() < CUTOFF:
                a, b, seed, index = todo.pop(0)
                record_seed(seed, f'comparison:{a}-vs-{b}:game-{index}')
                future = pool.submit(play_game, a, b, seed, index)
                pending[future] = (a, b, index)
            completed, _ = concurrent.futures.wait(pending, timeout=1, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in completed:
                key = pending.pop(future)
                row = future.result()
                with GAMES.open('a') as handle:
                    handle.write(json.dumps(row, sort_keys=True) + '\n')
                    handle.flush()
                    os.fsync(handle.fileno())
                done[key] = row
                a, b, _ = key
                pair_rows = [r for (x, y, _), r in done.items() if (x, y) == (a, b)]
                print(f'{a} vs {b}: {len(pair_rows)}/100, seed={row["seed"]}, winner={row["winner"]}, seconds={row["seconds"]:.2f}', flush=True)
                if len(pair_rows) == 100:
                    record = {'bot_a': a, 'bot_b': b, 'games': len(pair_rows),
                              'wins_a': sum(r['winner'] == 'a' for r in pair_rows),
                              'wins_b': sum(r['winner'] == 'b' for r in pair_rows),
                              'mean_seconds_per_game': sum(r['seconds'] for r in pair_rows) / len(pair_rows),
                              'seeds_start': min(r['seed'] for r in pair_rows)}
                    receipt = asyncio.run(table.write([record], row_ids=[f'{a}-vs-{b}']))
                    print('TABLE RECEIPT', receipt, flush=True)
    print('Cutoff reached or scheduled games finished', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['single', 'determinism', 'pilot', 'compare'])
    parser.add_argument('--a', choices=BOTS)
    parser.add_argument('--b', choices=BOTS)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--pairs', nargs='*')
    args = parser.parse_args()
    if args.mode == 'single':
        print(json.dumps(play_game(args.a, args.b, args.seed, 0)))
    elif args.mode == 'determinism':
        determinism(args.a or 'random', args.b or 'weighted')
    elif args.mode == 'pilot':
        determinism_path = REPORTS / 'simulator_determinism.json'
        if not determinism_path.exists() or not json.loads(determinism_path.read_text())['match']:
            raise SystemExit('Run and pass determinism first')
        pilot()
    else:
        determinism_path = REPORTS / 'simulator_determinism.json'
        if not determinism_path.exists() or not json.loads(determinism_path.read_text())['match']:
            raise SystemExit('Run and pass determinism first')
        compare(args.workers, args.pairs)


if __name__ == '__main__':
    main()
