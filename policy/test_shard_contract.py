"""Unit tests with temporary, deterministic fixtures, not teacher data."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from policy.shard_contract import validate_collection, validate_shard


FEATURE_HASH = "a" * 64
ACTION_HASH = "b" * 64
SCHEMA = {"feature_dim": 3, "action_dim": 4,
          "feature_schema_sha256": FEATURE_HASH, "action_schema_sha256": ACTION_HASH}


def fixture(seed=1, split="train"):
    return {"features": np.array([[0, 1, 2], [3, 4, 5]], dtype=np.float32),
            "legal_mask": np.array([[True, True, False, False], [False, True, True, False]]),
            "action": np.array([0, 2], dtype=np.int64), "seed": np.array(seed, dtype=np.int64),
            "teacher": np.array("fixture"), "split": np.array(split),
            "feature_schema_sha256": np.array(FEATURE_HASH),
            "action_schema_sha256": np.array(ACTION_HASH)}


class ShardContractTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def save(self, name, record):
        path = self.root / name
        np.savez_compressed(path, **record)
        return path

    def test_valid_shard_and_disjoint_collection(self):
        train = self.save("train.npz", fixture(seed=1))
        validation = self.save("validation.npz", fixture(seed=2, split="validation"))
        self.assertEqual(validate_shard(train, **SCHEMA).decisions, 2)
        result = validate_collection([train, validation], **SCHEMA)
        self.assertEqual(result, {"train_decisions": 2, "validation_decisions": 2,
                                  "validation_fraction": 0.5, "games": 2})

    def test_reused_seed_and_missing_split_are_rejected(self):
        train = self.save("train.npz", fixture(seed=1))
        same = self.save("same.npz", fixture(seed=1, split="validation"))
        with self.assertRaises(ValueError):
            validate_collection([train, same], **SCHEMA)
        with self.assertRaises(ValueError):
            validate_collection([train], **SCHEMA)
        with self.assertRaises(ValueError):
            validate_collection([train, same], io_workers=2, **SCHEMA)
        with self.assertRaises(ValueError):
            validate_collection([train], io_workers=2, **SCHEMA)

    def test_illegal_labels_forced_actions_and_bad_shapes_fail(self):
        variants = []
        bad = fixture(); bad["action"] = np.array([2, 2], dtype=np.int64); variants.append(bad)
        bad = fixture(); bad["action"] = np.array([0, 4], dtype=np.int64); variants.append(bad)
        bad = fixture(); bad["action"] = np.array([0, 2], dtype=np.int32); variants.append(bad)
        bad = fixture(); bad["legal_mask"][0] = [True, False, False, False]; variants.append(bad)
        bad = fixture(); bad["features"][0, 0] = np.nan; variants.append(bad)
        bad = fixture(); bad["features"] = bad["features"].astype(np.float64); variants.append(bad)
        bad = fixture(); bad["feature_schema_sha256"] = np.array("c" * 64); variants.append(bad)
        bad = fixture(); del bad["teacher"]; variants.append(bad)
        for index, record in enumerate(variants):
            with self.subTest(index=index), self.assertRaises(ValueError):
                validate_shard(self.save(f"bad{index}.npz", record), **SCHEMA)

    def test_object_arrays_rejected(self):
        record = fixture(); record["teacher"] = np.array({"unexpected": "object"}, dtype=object)
        with self.assertRaises(ValueError):
            validate_shard(self.save("object.npz", record), **SCHEMA)


if __name__ == "__main__":
    unittest.main()
