"""CPU evaluation with seed reservation and fail-closed game-start journal.

Run from catan-rsi with PYTHONHASHSEED=0. The workspace's pinned simulator
must be importable. All producers must use the same seed ledger. A claimed
but unfinished game is unresolved and is never automatically replayed.
Sealed evaluation requires a frozen SealedManifest and explicit launch flags.
The runner does not train models or manufacture policy checkpoints.
"""
import argparse
import asyncio
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

from catanatron import Game, RandomPlayer
from catanatron.models.player import Color, Player
from catanatron.players.weighted_random import WeightedRandomPlayer
from catanatron.players.value import ValueFunctionPlayer
from catanatron.players.minimax import AlphaBetaPlayer

from llm.eval_stats import SeedLedger
from policy.eval_stats import SealedManifest, independent_proportions, wilson_95

BOTS = {"random": RandomPlayer, "weighted": WeightedRandomPlayer,
        "value": ValueFunctionPlayer, "alphabeta": AlphaBetaPlayer}
COLORS = (Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE)
DEV_CUTOFF = 1796227200  # 2026-12-02 16:00 UTC; reserves final 90 minutes.
FINAL_CUTOFF = 1796232600  # 2026-12-02 17:30 UTC.


def _require_environment(final=False):
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("start Python with PYTHONHASHSEED=0")
    if time.time() >= (FINAL_CUTOFF if final else DEV_CUTOFF):
        raise RuntimeError("evaluation deadline reached")


def _validate_player(kind, checkpoint):
    if kind == "policy":
        if not checkpoint or not Path(checkpoint).is_file():
            raise ValueError("policy requires an existing checkpoint")
        from policy.player import load_policy_checkpoint
        load_policy_checkpoint(checkpoint)  # reject invalid envelopes before claiming a seed
    elif kind not in BOTS or checkpoint is not None:
        raise ValueError("unknown player or unexpected checkpoint")


def _construct_player(kind, color, checkpoint):
    if kind == "policy":
        from policy.player import PolicyPlayer
        return PolicyPlayer.from_checkpoint(color, checkpoint)
    return BOTS[kind](color)


class _SeatProxy(Player):
    """Defer choosing each player until the simulator has shuffled seats."""
    def __init__(self, color):
        super().__init__(color)
        self.delegate = None

    def before(self, game):
        # Game constructor calls this before roles have been assigned.
        pass

    def bind(self, game, delegate):
        self.delegate = delegate
        delegate.before(game)

    def decide(self, game, playable_actions):
        return self.delegate.decide(game, playable_actions)

    def step(self, game, action):
        self.delegate.step(game, action)

    def after(self, game):
        self.delegate.after(game)


def _play_reserved(seed, seat, players, focal, opponent, checkpoint=None, *, final=False):
    if players not in (2, 4) or type(seat) is not int or not 0 <= seat < players:
        raise ValueError("invalid player count or seat")
    slots = [_SeatProxy(color) for color in COLORS[:players]]
    game = Game(slots, seed=seed)
    focal_color = game.state.players[seat].color
    for index, proxy in enumerate(game.state.players):
        role = focal if index == seat else opponent
        proxy.bind(game, _construct_player(role, proxy.color, checkpoint if role == "policy" else None))
    def checked_decide(player, current_game, actions):
        _require_environment(final=final)
        decision = player.decide(current_game, actions)
        _require_environment(final=final)
        return decision
    started = time.perf_counter()
    winner = game.play(decide_fn=checked_decide)
    elapsed = time.perf_counter() - started
    if winner is not None and winner not in game.state.colors:
        raise RuntimeError("game returned an unknown winner")
    return {"seed": seed, "seat": seat, "players": players, "focal": focal,
            "opponent": opponent, "status": "draw" if winner is None else
            ("win" if winner == focal_color else "loss"),
            "winning_color": None if winner is None else winner.value,
            "elapsed_seconds": elapsed, "turns": game.state.num_turns}


class RunJournal:
    """One exclusively locked JSON document for planned and completed games.

    Every index changes pending -> started -> completed exactly once. A crash
    after started leaves an unresolved game; no replay is ever implied. The
    file must not be replaced, deleted or hand-edited while in use. Corruption
    fails closed, with ledger reservations remaining burned.
    """
    def __init__(self, path):
        self.path = Path(path)

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            return
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump({"version": 1, "runs": {}}, file)
            file.flush()
            os.fsync(file.fileno())
        directory = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    @contextmanager
    def _locked(self):
        with self.path.open("r+", encoding="utf-8") as file:
            fcntl.flock(file.fileno(), fcntl.LOCK_EX)
            try:
                data = json.load(file)
                if data.get("version") != 1 or not isinstance(data.get("runs"), dict):
                    raise ValueError("invalid evaluation journal")
                yield file, data
            finally:
                fcntl.flock(file.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _write(file, data):
        file.seek(0)
        json.dump(data, file, indent=2, sort_keys=True)
        file.write("\n")
        file.truncate()
        file.flush()
        os.fsync(file.fileno())

    def plan(self, run_id, arms, seed_start, ledger):
        """Reserve all seeds before a game is claimable; existing plans resume."""
        _require_environment()
        if not isinstance(run_id, str) or not run_id or type(seed_start) is not int or seed_start < 0:
            raise ValueError("invalid run identifier or starting seed")
        if not arms:
            raise ValueError("at least one arm is required")
        for arm in arms:
            if (set(arm) != {"name", "players", "games", "focal", "opponent", "checkpoint"}
                    or not isinstance(arm["name"], str) or not arm["name"]
                    or type(arm["players"]) is not int or arm["players"] not in (2, 4)
                    or type(arm["games"]) is not int or arm["games"] <= 0
                    or arm["games"] % arm["players"] or arm["opponent"] not in BOTS):
                raise ValueError("invalid arm specification or unbalanced seat count")
            _validate_player(arm["focal"], arm["checkpoint"])
        if len({arm["name"] for arm in arms}) != len(arms):
            raise ValueError("duplicate arm names")
        with self._locked() as (file, data):
            if run_id in data["runs"]:
                run = data["runs"][run_id]
                if run["arms"] != arms or run["seed_start"] != seed_start:
                    raise ValueError("run identifier already has a different plan")
                return run["batch_id"]
            total = sum(arm["games"] for arm in arms)
            seeds = list(range(seed_start, seed_start + total))
            batch_id = ledger.reserve(seeds, phase="policy-dev", purpose=f"evaluation:{run_id}")
            games = []
            for arm in arms:
                for index in range(arm["games"]):
                    games.append({"arm": arm["name"], "index": index, "seed": seeds[len(games)],
                                  "seat": index % arm["players"], "state": "pending"})
            data["runs"][run_id] = {"arms": arms, "seed_start": seed_start,
                                    "batch_id": batch_id, "games": games}
            self._write(file, data)
            return batch_id

    def claim(self, run_id, arm_name, index):
        _require_environment()
        with self._locked() as (file, data):
            run = data["runs"][run_id]
            game = next(g for g in run["games"] if g["arm"] == arm_name and g["index"] == index)
            if game["state"] != "pending":
                raise ValueError("game already started or completed; no replay")
            game["state"] = "started"
            self._write(file, data)
            return dict(game)

    def complete(self, run_id, arm_name, index, outcome):
        with self._locked() as (file, data):
            run = data["runs"][run_id]
            game = next(g for g in run["games"] if g["arm"] == arm_name and g["index"] == index)
            if game["state"] != "started" or outcome["seed"] != game["seed"] or outcome["seat"] != game["seat"]:
                raise ValueError("result does not match the started game")
            if outcome["status"] not in ("win", "loss", "draw"):
                raise ValueError("invalid outcome status")
            game.update({"state": "completed", "result": outcome})
            self._write(file, data)

    def snapshot(self, run_id):
        with self._locked() as (_, data):
            return data["runs"][run_id]

    def record_sealed(self, manifest_path, arm, index, outcome):
        """Durably record a sealed result, distinguishing draw before completion."""
        key = f"sealed:{Path(manifest_path).absolute()}:{arm}:{index}"
        with self._locked() as (file, data):
            if key in data["runs"]:
                raise ValueError("sealed outcome already recorded")
            data["runs"][key] = {"sealed_result": outcome}
            self._write(file, data)


def run_dev(journal, ledger, run_id):
    """Run unstarted games; reject unresolved previously-started games."""
    run = journal.snapshot(run_id)
    with ledger._locked() as ledger_file:
        batches, _, _ = ledger._read(ledger_file)
        ledger_file.seek(0)
        records = [json.loads(line) for line in ledger_file if line.strip()]
        matches = [r for r in records if r.get("event") == "reserve" and r.get("batch_id") == run["batch_id"]]
        if (len(matches) != 1 or matches[0].get("sealed") is not False
                or matches[0].get("purpose") != f"evaluation:{run_id}"
                or matches[0].get("seeds") != [g["seed"] for g in run["games"]]):
            raise ValueError("run does not match its seed ledger reservation")
        if batches[run["batch_id"]] and any(g["state"] != "completed" for g in run["games"]):
            raise ValueError("committed reservation has incomplete games")
    if any(g["state"] == "started" for g in run["games"]):
        raise ValueError("run contains unresolved started games; do not replay")
    for game in run["games"]:
        if game["state"] == "completed":
            continue
        _require_environment()
        arm = next(a for a in run["arms"] if a["name"] == game["arm"])
        claimed = journal.claim(run_id, game["arm"], game["index"])
        result = _play_reserved(claimed["seed"], claimed["seat"], arm["players"],
                                arm["focal"], arm["opponent"], arm["checkpoint"])
        journal.complete(run_id, game["arm"], game["index"], result)
        print(f"{run_id} {game['arm']} {game['index'] + 1}/{arm['games']}: {result['status']}", flush=True)
    with ledger._locked() as ledger_file:
        batches, _, _ = ledger._read(ledger_file)
        if not batches[run["batch_id"]]:
            ledger._append(ledger_file, {"event": "commit", "batch_id": run["batch_id"]})


def summarize(run):
    if any(g["state"] != "completed" for g in run["games"]):
        raise ValueError("incomplete evaluation arms")
    result = []
    for arm in run["arms"]:
        games = [g["result"] for g in run["games"] if g["arm"] == arm["name"]]
        if len(games) != arm["games"]:
            raise ValueError("incomplete evaluation arm")
        wins = sum(g["status"] == "win" for g in games)
        result.append({"matchup": arm["name"], "players": arm["players"], "games": len(games),
                       "wins": wins, "draws": sum(g["status"] == "draw" for g in games),
                       "elapsed_seconds": sum(g["elapsed_seconds"] for g in games),
                       "wilson_95": wilson_95(wins, len(games))})
    return result


def compare_arms(run, candidate, champion, *, alpha=0.10):
    summarize(run)
    arms = {arm["name"]: arm for arm in run["arms"]}
    a, b = arms[candidate], arms[champion]
    if a["players"] != b["players"] or a["opponent"] != b["opponent"]:
        raise ValueError("comparison arms must use the same opponent and player count")
    rows = lambda name: [{"seed": g["seed"], "win": g["result"]["status"] == "win"}
                         for g in run["games"] if g["arm"] == name]
    return independent_proportions(rows(candidate), rows(champion), alpha=alpha)


def run_sealed_game(manifest, journal, arm, index, focal, opponent, *, artifact,
                    champion_frozen=False, final_evaluation_launched=False):
    """Claim exactly once, save draw-aware outcome, then complete manifest.

    After a crash, an already-claimed game cannot be automatically replayed.
    The caller must keep the manifest, ledger, and journal on the same trusted
    local storage, and must compare the frozen artifact to the actual runner.
    """
    _require_environment(final=True)
    if champion_frozen is not True or final_evaluation_launched is not True:
        raise ValueError("explicit final freeze and launch are required")
    if not isinstance(manifest, SealedManifest):
        raise TypeError("manifest must be a SealedManifest")
    plan, allocation, _, _ = manifest.snapshot()
    if allocation is None or arm not in plan["arms"] or not Path(artifact).is_file():
        raise ValueError("missing sealed allocation, arm, or frozen artifact")
    if arm == "reference":
        if (focal, opponent) != ("value", "alphabeta"):
            raise ValueError("reference must be ValueFunction versus AlphaBeta")
        digest_key, checkpoint = "reference", None
    else:
        side, expected_opponent = arm.split("|", 1)
        if focal != "policy" or opponent != expected_opponent:
            raise ValueError("sealed player or opponent does not match manifest arm")
        digest_key, checkpoint = side, artifact
    if hashlib.sha256(Path(artifact).read_bytes()).hexdigest() != plan["hashes"][digest_key]:
        raise ValueError("frozen artifact digest mismatch")
    _validate_player(focal, checkpoint)
    if opponent not in BOTS:
        raise ValueError("unsupported opponent")
    with journal._locked() as (_, data):
        key = f"sealed:{Path(manifest.path).absolute()}:{arm}:{index}"
        if key in data["runs"]:
            raise ValueError("sealed outcome already recorded")
    seed, seat = manifest.claim_game(arm, index)
    result = _play_reserved(seed, seat, plan["participant_counts"][arm], focal, opponent, checkpoint, final=True)
    journal.record_sealed(manifest.path, arm, index, result)
    manifest.complete_game(arm, index, result["status"] == "win")
    return result


async def _publish(records, run_id):
    import qualia
    table = qualia.table("catan-policy-eval-smoke", title="Policy evaluation smoke games")
    rows = [{k: r[k] for k in ("matchup", "players", "games", "wins", "draws", "elapsed_seconds")}
            for r in records]
    receipt = await table.write(rows, row_ids=[f"{run_id}:{r['matchup']}" for r in rows])
    print("TABLE RECEIPT", receipt, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke"])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--output", default="reports/policy_eval_smoke.json")
    parser.add_argument("--ledger", default="reports/used_seeds.txt")
    parser.add_argument("--search-smoke", action="store_true")
    args = parser.parse_args()
    _require_environment()
    if args.seed_start < 4800000:
        raise ValueError("smoke seed start must be at least 4800000")
    if args.search_smoke:
        arms = [{"name": "value-vs-alphabeta-2p", "players": 2, "games": 2,
                 "focal": "value", "opponent": "alphabeta", "checkpoint": None},
                {"name": "weighted-vs-value-4p", "players": 4, "games": 4,
                 "focal": "weighted", "opponent": "value", "checkpoint": None}]
    else:
        arms = [{"name": f"{side}-{players}p", "players": players, "games": players,
                 "focal": "random", "opponent": "weighted", "checkpoint": None}
                for players in (2, 4) for side in ("candidate", "champion")]
    journal = RunJournal(args.output)
    journal.initialize()
    ledger = SeedLedger(args.ledger)
    journal.plan(args.run_id, arms, args.seed_start, ledger)
    run_dev(journal, ledger, args.run_id)
    summary = summarize(journal.snapshot(args.run_id))
    with journal._locked() as (file, data):
        data["runs"][args.run_id]["summary"] = summary
        journal._write(file, data)
    asyncio.run(_publish(summary, args.run_id))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
