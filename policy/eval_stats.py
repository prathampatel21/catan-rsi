"""Independent win-rate test and fail-closed sealed evaluation manifest.

The manifest and ledger must reside on local filesystems supporting POSIX
flock and fsync, and must not be copied, replaced, edited, or deleted. All
game runners must use claim_game before starting and complete_game afterwards.
A claim is an irrevocable start: an interrupted game remains unresolved and
must never be silently replayed. External runner side effects cannot be made
exactly-once by this file; execution outside this protocol is not prevented.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
import math
import os
from pathlib import Path

from llm.eval_stats import SeedLedger, wilson_95


@dataclass(frozen=True)
class IndependentResult:
    candidate_games: int
    candidate_wins: int
    champion_games: int
    champion_wins: int
    candidate_interval: tuple
    champion_interval: tuple
    difference: float
    z: float | None
    p_value: float
    reject: bool
    normal_approx_ok: bool


def _outcomes(rows):
    outcomes = {}
    for row in rows:
        try:
            seed, win = row["seed"], row["win"]
        except (KeyError, TypeError) as exc:
            raise ValueError("each outcome requires seed and win") from exc
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if type(win) not in (int, bool) or win not in (0, 1):
            raise ValueError("win must be binary")
        if seed in outcomes:
            raise ValueError("seed reused within an arm")
        outcomes[seed] = int(win)
    if not outcomes:
        raise ValueError("each arm must have at least one outcome")
    return outcomes


def independent_proportions(candidate_rows, champion_rows, *, alpha=0.10):
    """Pooled, one-sided z test for candidate win rate greater than champion.

    Rows contain seed and win (0/1); seed sets must be disjoint. The returned
    normal_approx_ok indicates all pooled expected cell counts are >= 5; a
    significant asymptotic p-value is not reliable when this flag is false.
    The caller handles any prespecified multiplicity correction across arms.
    """
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1")
    candidate, champion = _outcomes(candidate_rows), _outcomes(champion_rows)
    if candidate.keys() & champion.keys():
        raise ValueError("seed sets overlap across independent arms")
    n1, n2 = len(candidate), len(champion)
    w1, w2 = sum(candidate.values()), sum(champion.values())
    difference = w1 / n1 - w2 / n2
    pooled = (w1 + w2) / (n1 + n2)
    variance = pooled * (1 - pooled) * (1 / n1 + 1 / n2)
    approx_ok = min(n1 * pooled, n1 * (1 - pooled), n2 * pooled, n2 * (1 - pooled)) >= 5
    if variance == 0:
        z, p_value = None, 1.0
    else:
        z = difference / math.sqrt(variance)
        p_value = 0.5 * math.erfc(z / math.sqrt(2))
    return IndependentResult(n1, w1, n2, w2, wilson_95(w1, n1), wilson_95(w2, n2),
                             difference, z, p_value, difference > 0 and p_value < alpha,
                             approx_ok)


def _append(file, record):
    file.seek(0, os.SEEK_END)
    file.write(json.dumps(record, separators=(",", ":")) + "\n")
    file.flush()
    os.fsync(file.fileno())


def _label(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value.strip()


def _digest(value, name):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")
    return value


def _validate_seat_plan(opponents, arms, participant_counts, size):
    if (not isinstance(opponents, list) or len(opponents) not in (2, 4)
            or any(not isinstance(x, str) or not x.strip() or x != x.strip() or "|" in x for x in opponents)
            or len(set(opponents)) != len(opponents)):
        raise ValueError("provide two or four distinct opponent names without '|'")
    expected_arms = [f"{player}|{opponent}" for opponent in opponents for player in ("v1", "champion")]
    expected_arms.append("reference")
    if arms != expected_arms or not isinstance(participant_counts, dict) or set(participant_counts) != set(arms):
        raise ValueError("arms and participant counts do not match the opponent plan")
    if any(type(count) is not int or count not in (2, 4) for count in participant_counts.values()):
        raise ValueError("only two-player and four-player games are supported")
    if participant_counts["reference"] != 2:
        raise ValueError("the ValueFunction-vs-AlphaBeta reference must have two players")
    if any(participant_counts[f"v1|{opponent}"] != participant_counts[f"champion|{opponent}"]
           for opponent in opponents):
        raise ValueError("v1 and champion must use the same player count for each opponent")
    if type(size) is not int or size <= 0 or any(size % count for count in participant_counts.values()):
        raise ValueError("games_per_arm must be a positive multiple of each arm's player count")


class SealedManifest:
    """A single immutable plan and at-most-once game-start journal.

    Initialize only after the final freeze; allocate only at final launch.
    Every arm receives fresh disjoint seeds and rotates its actual player seats.
    For durability the caller must never delete, replace or copy the manifest
    or ledger, and must register all prior seeds in the shared ledger first.
    """

    def __init__(self, path, ledger):
        if not isinstance(ledger, SeedLedger):
            raise TypeError("ledger must be a SeedLedger")
        self.path = Path(path).absolute()
        self.ledger = ledger

    @property
    def _purpose(self):
        return "sealed-manifest:" + str(self.path)

    @contextmanager
    def _locked(self):
        with self.path.open("r+", encoding="utf-8") as file:
            fcntl.flock(file.fileno(), fcntl.LOCK_EX)
            try:
                yield file
            finally:
                fcntl.flock(file.fileno(), fcntl.LOCK_UN)

    def initialize(self, opponents, games_per_arm, *, opponent_player_counts,
                   reference_player_count, v1_sha256, champion_sha256,
                   reference_sha256, champion_frozen=False):
        """Create an immutable two- or four-opponent plan without generating seeds."""
        if champion_frozen is not True:
            raise ValueError("champion must be explicitly frozen")
        if not isinstance(opponents, (tuple, list)):
            raise ValueError("opponents must be a sequence of two or four names")
        opponents = [_label(opponent, "opponent") for opponent in opponents]
        if not isinstance(opponent_player_counts, dict) or set(opponent_player_counts) != set(opponents):
            raise ValueError("opponent_player_counts must specify exactly the selected opponents")
        hashes = {"v1": _digest(v1_sha256, "v1_sha256"),
                  "champion": _digest(champion_sha256, "champion_sha256"),
                  "reference": _digest(reference_sha256, "reference_sha256")}
        arms = [f"{player}|{opponent}" for opponent in opponents for player in ("v1", "champion")]
        arms.append("reference")
        participant_counts = {f"{player}|{opponent}": opponent_player_counts[opponent]
                              for opponent in opponents for player in ("v1", "champion")}
        participant_counts["reference"] = reference_player_count
        _validate_seat_plan(opponents, arms, participant_counts, games_per_arm)
        plan = {"event": "plan", "path": str(self.path), "ledger": str(self.ledger.path.absolute()),
                "opponents": opponents, "arms": arms, "participant_counts": participant_counts,
                "games_per_arm": games_per_arm, "hashes": hashes}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            _append(file, plan)
        directory_fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    def _state(self, file):
        file.seek(0)
        text = file.read()
        if not text.endswith("\n"):
            raise ValueError("incomplete manifest; manual recovery required")
        try:
            records = [json.loads(line) for line in text.splitlines()]
            plan = records[0]
            if (plan["event"] != "plan" or plan["path"] != str(self.path)
                    or plan["ledger"] != str(self.ledger.path.absolute())):
                raise ValueError
            arms, size = plan["arms"], plan["games_per_arm"]
            _validate_seat_plan(plan["opponents"], arms, plan["participant_counts"], size)
            for name in ("v1", "champion", "reference"):
                _digest(plan["hashes"][name], name)
            allocation, claims, completed = None, set(), {}
            for event in records[1:]:
                kind = event["event"]
                if kind == "allocate":
                    seeds = event["seeds"]
                    if (allocation is not None or not isinstance(event["batch_id"], str)
                            or not isinstance(seeds, list) or len(seeds) != size * len(arms)
                            or any(type(x) is not int or x < 0 for x in seeds)
                            or len(set(seeds)) != len(seeds)):
                        raise ValueError
                    allocation = event
                elif kind == "claim":
                    key = (event["arm"], event["index"])
                    if (allocation is None or key in claims or key[0] not in arms
                            or type(key[1]) is not int or not 0 <= key[1] < size):
                        raise ValueError
                    claims.add(key)
                elif kind == "complete":
                    key = (event["arm"], event["index"])
                    win = event["win"]
                    if (type(key[1]) is not int or key not in claims or key in completed
                            or type(win) not in (int, bool) or win not in (0, 1)):
                        raise ValueError
                    completed[key] = int(win)
                else:
                    raise ValueError
            return plan, allocation, claims, completed
        except (ValueError, KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid manifest; manual recovery required") from exc

    def allocate(self, *, champion_frozen=False, final_evaluation_launched=False):
        """Reserve once or reattach the previously reserved batch after a crash.

        No seeds are generated unless both flags are explicitly True. Existing
        ledger allocation is recovered by manifest path rather than redrawn.
        """
        if champion_frozen is not True or final_evaluation_launched is not True:
            raise ValueError("champion freeze and final launch must be explicit")
        with self._locked() as file:
            plan, allocation, _, _ = self._state(file)
            if allocation is not None:
                return allocation["batch_id"]
            with self.ledger._locked() as ledger_file:
                self.ledger._read(ledger_file)
                ledger_file.seek(0)
                matches = [json.loads(line) for line in ledger_file if line.strip()]
                matches = [r for r in matches if r.get("event") == "reserve"
                           and r.get("sealed") and r.get("purpose") == self._purpose]
            if matches:
                reservation = matches[0]
                batch_id, seeds = reservation["batch_id"], reservation["seeds"]
                if len(matches) != 1 or len(seeds) != len(plan["arms"]) * plan["games_per_arm"]:
                    raise ValueError("ledger reservation does not match manifest")
            else:
                batch_id, seeds = self.ledger.allocate_sealed_batch(
                    len(plan["arms"]) * plan["games_per_arm"], purpose=self._purpose,
                    champion_frozen=True, final_evaluation_launched=True)
            _append(file, {"event": "allocate", "batch_id": batch_id, "seeds": seeds})
            return batch_id

    def claim_game(self, arm, index):
        """Burn a game start and return (seed, seat); repeat claims fail."""
        with self._locked() as file:
            plan, allocation, claims, _ = self._state(file)
            if allocation is None or arm not in plan["arms"] or type(index) is not int or not 0 <= index < plan["games_per_arm"]:
                raise ValueError("unknown or unallocated game")
            if (arm, index) in claims:
                raise ValueError("game was already claimed; no automatic replay")
            offset = plan["arms"].index(arm) * plan["games_per_arm"] + index
            _append(file, {"event": "claim", "arm": arm, "index": index})
            return allocation["seeds"][offset], index % plan["participant_counts"][arm]

    def complete_game(self, arm, index, win):
        """Save the binary result for a previously claimed game exactly once."""
        if type(index) is not int:
            raise ValueError("index must be an integer")
        if type(win) not in (int, bool) or win not in (0, 1):
            raise ValueError("win must be binary")
        with self._locked() as file:
            _, _, claims, completed = self._state(file)
            if (arm, index) not in claims or (arm, index) in completed:
                raise ValueError("game not claimed or already completed")
            _append(file, {"event": "complete", "arm": arm, "index": index, "win": int(win)})

    def outcomes(self, arm):
        """Return complete arm outcomes as seed/seat/win mappings for the test."""
        with self._locked() as file:
            plan, allocation, _, completed = self._state(file)
            if allocation is None or arm not in plan["arms"]:
                raise ValueError("unknown or unallocated arm")
            size = plan["games_per_arm"]
            if any((arm, index) not in completed for index in range(size)):
                raise ValueError("arm has unresolved games")
            offset = plan["arms"].index(arm) * size
            return [{"seed": allocation["seeds"][offset + index], "seat": index % plan["participant_counts"][arm],
                     "win": completed[(arm, index)]} for index in range(size)]

    def finalize(self):
        """Commit the ledger only after every game is complete; safe to retry."""
        with self._locked() as file:
            plan, allocation, _, completed = self._state(file)
            total = len(plan["arms"]) * plan["games_per_arm"]
            if allocation is None or len(completed) != total:
                raise ValueError("cannot finalize while games remain unresolved")
            with self.ledger._locked() as ledger_file:
                batches, _, _ = self.ledger._read(ledger_file)
                ledger_file.seek(0)
                reservations = [json.loads(line) for line in ledger_file if line.strip()]
                matches = [r for r in reservations if r.get("event") == "reserve"
                           and r.get("batch_id") == allocation["batch_id"]]
                if (len(matches) != 1 or not matches[0].get("sealed")
                        or matches[0].get("purpose") != self._purpose
                        or matches[0].get("seeds") != allocation["seeds"]):
                    raise ValueError("manifest and ledger reservation differ")
                if not batches[allocation["batch_id"]]:
                    self.ledger._append(ledger_file, {"event": "commit", "batch_id": allocation["batch_id"]})
            return allocation["batch_id"]

    def snapshot(self):
        """Return plan, allocation, claimed keys and completed outcomes."""
        with self._locked() as file:
            return self._state(file)
