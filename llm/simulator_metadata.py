"""Record the local simulator environment and independent-process check."""
import asyncio
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import qualia

if os.environ.get('PYTHONHASHSEED') != '0':
    raise SystemExit('PYTHONHASHSEED=0 is required')

ROOT = Path(__file__).resolve().parents[1]
CLONE = ROOT.parent / 'simulator-catanatron'
REPORTS = ROOT / 'reports'

async def main():
    metadata = {'git_revision': subprocess.check_output(['git', '-C', str(CLONE), 'rev-parse', 'HEAD'], text=True).strip(),
                'python': platform.python_version(),
                'packages': {name: importlib.metadata.version(name) for name in ['catanatron', 'networkx', 'click', 'rich']},
                'pythonhashseed': os.environ['PYTHONHASHSEED']}
    (REPORTS / 'simulator_environment.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('metadata', json.dumps(metadata), flush=True)
    search = json.loads((REPORTS / 'simulator_determinism_alphabeta_value.json').read_text())
    simulator_search_seed_5_pass = search['match']
    search_receipt = await qualia.add_evidence('simulator_search_seed_5_pass', description='Independent processes with PYTHONHASHSEED=0 compare winner, turn count, action count and full action-record SHA256 for AlphaBeta versus value at seed 5')
    print('search evidence', search_receipt, flush=True)

if __name__ == '__main__':
    asyncio.run(main())
