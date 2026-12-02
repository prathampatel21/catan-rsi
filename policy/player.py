"""Small neural Catan policy over catanatron's built-in public features.

1v1 only: feature ordering (614 dims) and action space (332 actions) depend on
player count, so a 2-player checkpoint cannot play 4-player games.
Run every script with PYTHONHASHSEED=0.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from catanatron.features import create_sample_vector, get_feature_ordering
from catanatron.gym.envs import action_space as A
from catanatron.models.player import Color, Player

NUM_PLAYERS = 2
MAP_TYPE = "BASE"
# The action array is identical for any two colors; fix them so the schema is stable.
SCHEMA_COLORS = (Color.RED, Color.BLUE)
FEATURES = get_feature_ordering(NUM_PLAYERS)
ACTIONS = A.get_action_array(SCHEMA_COLORS, MAP_TYPE)
FEATURE_DIM, ACTION_DIM = len(FEATURES), len(ACTIONS)
FEATURE_SCHEMA_SHA256 = hashlib.sha256("\n".join(FEATURES).encode()).hexdigest()
ACTION_SCHEMA_SHA256 = hashlib.sha256(repr(ACTIONS).encode()).hexdigest()
CHECKPOINT_FORMAT = "catan-policy-v1"


def action_index(action):
    return A.to_action_space(action, SCHEMA_COLORS, MAP_TYPE)


def encode(game, color, actions):
    """Return (features float32[FEATURE_DIM], legal mask bool[ACTION_DIM], legal indices)."""
    x = np.asarray(create_sample_vector(game, color, FEATURES), dtype=np.float32)
    idx = [action_index(a) for a in actions]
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
    net = PolicyNet(ckpt["hidden"], ckpt["layers"])
    net.load_state_dict(ckpt["state_dict"])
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
