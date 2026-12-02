"""Validate per-game teacher shards without loading executable pickle objects.

A shard is an NPZ with fields features, legal_mask, action, seed, teacher,
split, feature_schema_sha256 and action_schema_sha256. This module does not
collect data, reserve seeds, train a model or decide how splits are assigned.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np


FIELDS = frozenset({"features", "legal_mask", "action", "seed", "teacher", "split",
                    "feature_schema_sha256", "action_schema_sha256"})


@dataclass(frozen=True)
class ShardSummary:
    path: str
    seed: int
    decisions: int
    teacher: str
    split: str


def _text_scalar(value, name):
    if value.shape != () or value.dtype.kind != "U":
        raise ValueError(f"{name} must be a Unicode scalar")
    result = value.item()
    if not result or not result.strip():
        raise ValueError(f"{name} must be nonempty")
    return result


def _digest(value, name):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def validate_shard(path, *, feature_dim, action_dim, feature_schema_sha256, action_schema_sha256):
    """Validate one shard and return its non-sensitive summary.

    The caller provides the pinned schema dimensions and hashes from the
    actual feature and action modules, not from the shard being checked.
    """
    if type(feature_dim) is not int or feature_dim < 1 or type(action_dim) is not int or action_dim < 2:
        raise ValueError("invalid feature or action dimension")
    feature_schema_sha256 = _digest(feature_schema_sha256, "feature schema")
    action_schema_sha256 = _digest(action_schema_sha256, "action schema")
    with np.load(Path(path), allow_pickle=False) as shard:
        if len(shard.files) != len(FIELDS) or frozenset(shard.files) != FIELDS:
            raise ValueError("missing or unexpected shard fields")
        features, mask, action = shard["features"], shard["legal_mask"], shard["action"]
        seed = shard["seed"]
        teacher, split = _text_scalar(shard["teacher"], "teacher"), _text_scalar(shard["split"], "split")
        feature_hash = _text_scalar(shard["feature_schema_sha256"], "feature schema")
        action_hash = _text_scalar(shard["action_schema_sha256"], "action schema")
        if feature_hash != feature_schema_sha256 or action_hash != action_schema_sha256:
            raise ValueError("shard schema fingerprint mismatch")
        if split not in ("train", "validation"):
            raise ValueError("split must be train or validation")
        if seed.shape != () or seed.dtype.kind not in "iu" or int(seed.item()) < 0:
            raise ValueError("seed must be a nonnegative integer scalar")
        if features.dtype != np.float32 or features.ndim != 2 or features.shape[1] != feature_dim:
            raise ValueError("features must be float32 [N, feature_dim]")
        n = features.shape[0]
        if n == 0 or not np.isfinite(features).all():
            raise ValueError("features must contain finite decisions")
        if mask.dtype != np.bool_ or mask.shape != (n, action_dim):
            raise ValueError("legal mask must be bool [N, action_dim]")
        if action.dtype != np.int64 or action.shape != (n,):
            raise ValueError("action must be int64 [N]")
        if (mask.sum(axis=1) <= 1).any():
            raise ValueError("all examples must be non-forced decisions")
        if (action < 0).any() or (action >= action_dim).any() or not mask[np.arange(n), action].all():
            raise ValueError("each action must be in range and legal")
        return ShardSummary(str(path), int(seed.item()), n, teacher, split)


def validate_collection(paths, *, io_workers=1, progress=False, **schema):
    """Require unique game seeds and nonempty disjoint train/validation sets."""
    if io_workers < 1:
        raise ValueError("io_workers must be positive")
    validate = partial(validate_shard, **schema)
    if io_workers == 1:
        iterator = map(validate, paths)
        if progress:
            from tqdm import tqdm
            iterator = tqdm(iterator, total=len(paths), desc="Validate shards", unit="shard")
        summaries = list(iterator)
    else:
        with ThreadPoolExecutor(max_workers=io_workers) as pool:
            iterator = pool.map(validate, paths)
            if progress:
                from tqdm import tqdm
                iterator = tqdm(iterator, total=len(paths), desc="Validate shards", unit="shard")
            summaries = list(iterator)
    seeds = [item.seed for item in summaries]
    if not summaries or len(seeds) != len(set(seeds)):
        raise ValueError("collection is empty or reuses a game seed")
    counts = {split: sum(item.decisions for item in summaries if item.split == split)
              for split in ("train", "validation")}
    if not counts["train"] or not counts["validation"]:
        raise ValueError("both train and validation splits must be nonempty")
    return {"train_decisions": counts["train"], "validation_decisions": counts["validation"],
            "validation_fraction": counts["validation"] / sum(counts.values()),
            "games": len(summaries)}
