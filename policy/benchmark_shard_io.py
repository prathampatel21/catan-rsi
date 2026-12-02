"""Correctness-gated short probe of shard reads on the active host."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import time

import numpy as np
import qualia
from tqdm import tqdm
from policy import player
from policy.shard_contract import validate_shard


def read_shard(path):
    result = validate_shard(path, feature_dim=player.FEATURE_DIM, action_dim=player.ACTION_DIM,
                            feature_schema_sha256=player.FEATURE_SCHEMA_SHA256,
                            action_schema_sha256=player.ACTION_SCHEMA_SHA256)
    digest = hashlib.sha256()
    with np.load(path, allow_pickle=False) as shard:
        for key in ("features", "legal_mask", "action"):
            digest.update(shard[key].tobytes())
    return result.seed, result.split, result.decisions, digest.hexdigest()


def measure(paths, workers, label):
    started = time.perf_counter()
    if workers == 1:
        results = list(tqdm(map(read_shard, paths), total=len(paths), desc=label))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(tqdm(pool.map(read_shard, paths), total=len(paths), desc=label))
    return results, time.perf_counter() - started


def main():
    groups = [[f"data/bc/game_{seed}.npz" for seed in range(start, start + 30)]
              for start in (6035000, 6036000)]
    records = []
    for number, order in enumerate(((1, 6), (6, 1))):
        reference = None
        for workers in order:
            results, elapsed = measure(groups[number], workers, f"Group {number + 1}, workers {workers}")
            if reference is None:
                reference = results
            elif results != reference:
                raise AssertionError("parallel read did not reproduce serial shard contents")
            records.append({"group": number + 1, "workers": workers, "shards": len(results),
                            "seconds": elapsed, "shards_per_second": len(results) / elapsed})
    receipt = asyncio.run(qualia.table("catan-shard-io-probe", title="Shard I/O on training host").write(
        records, row_ids=[f"group-{r['group']}-workers-{r['workers']}" for r in records]))
    print("SHARD IO", records, "TABLE", receipt, flush=True)


if __name__ == "__main__":
    main()
