"""Small neural Catan policy over catanatron's built-in public features.

1v1 only: feature ordering (614 dims) and action space (332 actions) depend on
player count, so a 2-player checkpoint cannot play 4-player games.
Run every script with PYTHONHASHSEED=0.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from catanatron.features import create_sample_vector
from catanatron.models.enums import ActionType, RESOURCES
from catanatron.models.player import Color, Player

NUM_PLAYERS = 2
MAP_TYPE = "BASE"
SCHEMA_COLORS = (Color.RED, Color.BLUE)


def _decode_schema_value(value):
    if isinstance(value, dict) and set(value) == {"color"}:
        return Color[value["color"]]
    if isinstance(value, dict) and set(value) == {"tuple"}:
        return tuple(_decode_schema_value(item) for item in value["tuple"])
    if value is None or type(value) in (int, str):
        return value
    raise ValueError("invalid frozen action schema")


with (Path(__file__).parent / "schema_1v1.json").open(encoding="utf-8") as schema_file:
    _schema = json.load(schema_file)
if _schema.get("version") != 1:
    raise ValueError("unsupported frozen schema version")
FEATURES = _schema["features"]
ACTIONS = [(ActionType[kind], _decode_schema_value(value)) for kind, value in _schema["actions"]]
FEATURE_DIM, ACTION_DIM = len(FEATURES), len(ACTIONS)
if (FEATURE_DIM != 614 or ACTION_DIM != 332
        or hashlib.sha256("\n".join(FEATURES).encode()).hexdigest() != _schema["original_feature_schema_sha256"]
        or hashlib.sha256(repr(ACTIONS).encode()).hexdigest() != _schema["action_schema_sha256"]):
    raise ValueError("frozen 1v1 schema failed validation")
ACTION_TO_INDEX = {action: index for index, action in enumerate(ACTIONS)}
if len(ACTION_TO_INDEX) != ACTION_DIM:
    raise ValueError("frozen action schema contains duplicates")
BANK_FEATURE_INDICES = tuple(FEATURES.index(f"BANK_{resource}") for resource in RESOURCES)
FEATURE_SCHEMA_SHA256 = hashlib.sha256(("bank-resource-redacted-v1\n" + "\n".join(FEATURES)).encode()).hexdigest()
ACTION_SCHEMA_SHA256 = _schema["action_schema_sha256"]
CHECKPOINT_FORMAT = "catan-policy-v1"


def action_index(action):
    try:
        return ACTION_TO_INDEX[(action.action_type, action.value)]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"unsupported action: {action!r}") from exc


def encode(game, color, actions):
    """Return (features float32[FEATURE_DIM], legal mask bool[ACTION_DIM], legal indices)."""
    if game.friendly_robber:
        raise ValueError("friendly robber can expose hidden victory points through the legal mask")
    x = np.asarray(create_sample_vector(game, color, FEATURES), dtype=np.float32)
    if x.shape != (FEATURE_DIM,) or not np.isfinite(x).all():
        raise ValueError("invalid 1v1 feature vector")
    x[list(BANK_FEATURE_INDICES)] = 0.0
    idx = [action_index(a) for a in actions]
    if len(set(idx)) != len(idx):
        raise ValueError("multiple legal actions share an index")
    mask = np.zeros(ACTION_DIM, dtype=np.bool_)
    mask[idx] = True
    return x, mask, idx


class PolicyNet(nn.Module):
    def __init__(self, hidden=512, layers=3):
        super().__init__()
        dims = [FEATURE_DIM] + [hidden] * layers
        blocks = []
        for a, b in zip(dims, dims[1:]):
            blocks += [nn.Linear(a, b), nn.ReLU()]
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden, ACTION_DIM)
        self.register_buffer("mean", torch.zeros(FEATURE_DIM))
        self.register_buffer("std", torch.ones(FEATURE_DIM))

    def forward(self, x):
        return self.head(self.body((x - self.mean) / self.std))


def load_policy_checkpoint(path):
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    if ckpt.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("not a catan-policy-v1 checkpoint")
    if ckpt["feature_schema_sha256"] != FEATURE_SCHEMA_SHA256 or ckpt["action_schema_sha256"] != ACTION_SCHEMA_SHA256:
        raise ValueError("checkpoint schema does not match installed catanatron")
    # Meta initialization avoids consuming the global PyTorch RNG merely to
    # overwrite randomly initialized parameters with checkpoint weights.
    with torch.device("meta"):
        net = PolicyNet(ckpt["hidden"], ckpt["layers"])
    net.load_state_dict(ckpt["state_dict"], assign=True)
    net.eval()
    return net


def save_policy_checkpoint(net, path, hidden, layers, meta=None):
    torch.save({"format": CHECKPOINT_FORMAT, "hidden": hidden, "layers": layers,
                "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
                "action_schema_sha256": ACTION_SCHEMA_SHA256,
                "meta": meta or {}, "state_dict": net.state_dict()}, Path(path))


class PolicyPlayer(Player):
    """Greedy masked-argmax player. Deterministic; uses no RNG."""

    def __init__(self, color, net):
        super().__init__(color)
        self.net = net

    @classmethod
    def from_checkpoint(cls, color, path):
        return cls(color, load_policy_checkpoint(path))

    def scores(self, game, actions):
        x, mask, idx = encode(game, self.color, actions)
        with torch.no_grad():
            logits = self.net(torch.from_numpy(x)[None])[0].numpy()
        return logits[idx]

    def decide(self, game, actions):
        if len(actions) == 1:
            return actions[0]
        return actions[int(np.argmax(self.scores(game, actions)))]
