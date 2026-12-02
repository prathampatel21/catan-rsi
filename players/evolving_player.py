"""EvolvingPlayer - the organism.

This is the ONLY file the outer researcher (Qualia) may modify.
The genome is the WEIGHTS dict plus the scoring code below. Everything
else in the repo - the harness, the baselines, the game engine - is
frozen: those are the rules of the world, not the organism.
"""
import random

from catanatron.models.player import Player

# ---- GENOME: weights the outer researcher may tune (or extend) ----
WEIGHTS = {
    # action-type priors
    "BUILD_CITY": 100.0,
    "BUILD_SETTLEMENT": 80.0,
    "BUY_DEV_CARD": 25.0,
    "PLAY_KNIGHT_CARD": 15.0,
    "BUILD_ROAD": 10.0,
    "MOVE_ROBBER": 5.0,
    # settlement/city site features
    "pip": 3.0,        # score per production pip at the site
    "diversity": 4.0,  # score per distinct resource at the site
    "port": 6.0,       # bonus if the site sits on a port
    "jitter": 0.01,    # tiny random tie-break between equal actions
}
# ---- END GENOME ----

VERSION = "v0"


def site_features(game, node_id):
    """Production quality of a settlement/city site."""
    board = game.state.board
    prod = board.map.node_production.get(node_id, {})
    pips = sum(prod.values())
    diversity = len(prod)
    port = any(node_id in nodes for nodes in board.map.port_nodes.values())
    return pips, diversity, port


class EvolvingPlayer(Player):
    """Heuristic player: scores each legal action and takes the max."""

    def decide(self, game, playable_actions):
        if len(playable_actions) == 1:
            return playable_actions[0]
        best, best_score = None, float("-inf")
        for action in playable_actions:
            s = self.score(game, action)
            if s > best_score:
                best, best_score = action, s
        return best

    def score(self, game, action):
        w = WEIGHTS
        name = action.action_type.name
        score = w.get(name, 0.0)
        if name in ("BUILD_SETTLEMENT", "BUILD_CITY"):
            pips, diversity, port = site_features(game, action.value)
            score += w["pip"] * pips + w["diversity"] * diversity
            if port:
                score += w["port"]
        return score + getattr(game.state, "random", random).random() * w["jitter"]
