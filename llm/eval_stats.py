"""Statistical gates and a crash-safe, process-safe seed reservation ledger.

The ledger stores plaintext seed values together with phase and purpose.
Reservations are permanent: a crash, aborted run or missing commit never
releases seeds. The caller must register all historically used seeds before
allocating new ones. The ledger must be kept on a local filesystem with working
POSIX flock and must not be removed, replaced, or edited concurrently.
Final seeds are generated and recorded only after explicit freeze and launch.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
import math
import os
from pathlib import Path
import secrets
import uuid


@dataclass(frozen=True)
class PairedResult:
    games: int
    candidate_wins: int
    champion_wins: int
    candidate_only: int
    champion_only: int
    p_value: float
    reject: bool


def wilson_95(wins, games):
    """Return the unrounded two-sided 95% Wilson score interval."""
    if type(wins) is not int or type(games) is not int or games <= 0 or not 0 <= wins <= games:
        raise ValueError("wins and games must be integer counts with 0 <= wins <= games and games > 0")
    z = 1.959963984540054
    p = wins / games
    denominator = 1 + z * z / games
    center = (p + z * z / (2 * games)) / denominator
    half = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def _paired_rows(rows):
    result = {}
    for row in rows:
        try:
            seed, seat, win = row["seed"], row["seat"], row["win"]
        except (KeyError, TypeError) as exc:
            raise ValueError("each outcome requires seed, seat and win fields") from exc
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if type(seat) is not int or not 0 <= seat < 4:
            raise ValueError("seat must be an integer from 0 to 3")
        if type(win) not in (int, bool) or win not in (0, 1):
            raise ValueError("win must be binary")
        key = (seed, seat)
        if key in result:
            raise ValueError("duplicate seed-seat key")
        result[key] = int(win)
    if not result:
        raise ValueError("paired outcomes must not be empty")
    return result


def paired_mcnemar(candidate_rows, champion_rows):
    """Exact one-sided paired binomial test for candidate improvement at 0.10.

    Rows are mappings with seed, seat (0-3), and win (0/1) keys. Pairing does
    not by itself establish identical opponent mix or other game conditions.
    """
    candidate = _paired_rows(candidate_rows)
    champion = _paired_rows(champion_rows)
    if candidate.keys() != champion.keys():
        raise ValueError("candidate and champion seed-seat keys differ")
    candidate_only = sum(candidate[k] == 1 and champion[k] == 0 for k in candidate)
    champion_only = sum(candidate[k] == 0 and champion[k] == 1 for k in candidate)
    discordant = candidate_only + champion_only
    p_value = sum(math.comb(discordant, k) for k in range(candidate_only, discordant + 1)) / (1 << discordant)
    return PairedResult(len(candidate), sum(candidate.values()), sum(champion.values()),
                        candidate_only, champion_only, p_value,
                        candidate_only > champion_only and p_value < 0.10)


def _check_seed(seed):
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    return seed


def _check_label(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value.strip()


class SeedLedger:
    """Reserve seed batches atomically, then optionally mark them committed.

    Ledger file is append-only JSONL and defaults to reports/used_seeds.txt.
    Historical seeds can be reserved using reserve() and then committed. A
    sealed batch is restricted to one reservation per ledger, including failed
    or interrupted evaluations; recovering from a crash requires an explicit
    human decision rather than silently drawing a new final batch.
    """

    def __init__(self, path="reports/used_seeds.txt"):
        self.path = Path(path)

    @contextmanager
    def _locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "r+", encoding="utf-8") as file:
            fcntl.flock(file.fileno(), fcntl.LOCK_EX)
            try:
                directory_fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
                yield file
            finally:
                fcntl.flock(file.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _read(file):
        file.seek(0)
        text = file.read()
        if text and not text.endswith("\n"):
            raise ValueError("incomplete seed ledger; manual recovery required")
        batches, used, sealed = {}, set(), False
        for line in text.splitlines():
            try:
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError
                batch_id = event["batch_id"]
                if not isinstance(batch_id, str) or not batch_id:
                    raise ValueError
                if event["event"] == "reserve":
                    seeds = event["seeds"]
                    is_sealed = event["sealed"]
                    phase = _check_label(event["phase"], "phase")
                    _check_label(event["purpose"], "purpose")
                    if (batch_id in batches or type(is_sealed) is not bool
                            or not isinstance(seeds, list) or not seeds
                            or any(type(seed) is not int or seed < 0 for seed in seeds)
                            or len(set(seeds)) != len(seeds) or used.intersection(seeds)
                            or (is_sealed != (phase.casefold() == "final"))
                            or (is_sealed and sealed)):
                        raise ValueError
                    batches[batch_id] = False
                    used.update(seeds)
                    sealed |= is_sealed
                elif event["event"] == "commit":
                    if batch_id not in batches or batches[batch_id]:
                        raise ValueError
                    batches[batch_id] = True
                else:
                    raise ValueError
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError("invalid seed ledger; manual recovery required") from exc
        return batches, used, sealed

    @staticmethod
    def _append(file, event):
        file.seek(0, os.SEEK_END)
        file.write(json.dumps(event, separators=(",", ":")) + "\n")
        file.flush()
        os.fsync(file.fileno())

    def reserve(self, seeds, *, phase, purpose):
        """Permanently reserve and log an explicit non-final seed batch."""
        phase = _check_label(phase, "phase")
        purpose = _check_label(purpose, "purpose")
        if phase.casefold() == "final":
            raise ValueError("final seeds must use allocate_sealed_batch")
        seeds = [_check_seed(seed) for seed in seeds]
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("seed batch must be nonempty and contain no duplicates")
        with self._locked() as file:
            _, used, _ = self._read(file)
            if used.intersection(seeds):
                raise ValueError("seed collision with an existing reservation")
            batch_id = uuid.uuid4().hex
            self._append(file, {"event": "reserve", "batch_id": batch_id,
                                "sealed": False, "phase": phase, "purpose": purpose,
                                "seeds": seeds})
        return batch_id

    def allocate_sealed_batch(self, count, *, purpose, champion_frozen=False,
                              final_evaluation_launched=False):
        """Draw and record final seeds only at a frozen final evaluation launch.

        Run both players on the same seed-seat keys. A failed run still burns
        the one allowed final reservation. The ledger contains plaintext seeds.
        """
        if champion_frozen is not True or final_evaluation_launched is not True:
            raise ValueError("champion freeze and final launch must both be explicit")
        purpose = _check_label(purpose, "purpose")
        if type(count) is not int or count <= 0:
            raise ValueError("count must be a positive integer")
        with self._locked() as file:
            _, used, sealed = self._read(file)
            if sealed:
                raise ValueError("a final batch is already reserved")
            seeds, chosen = [], set()
            for _ in range(count * 32):
                if len(seeds) == count:
                    break
                seed = secrets.randbits(128)
                if seed not in used and seed not in chosen:
                    seeds.append(seed)
                    chosen.add(seed)
            if len(seeds) != count:
                raise RuntimeError("could not allocate a collision-free sealed batch")
            batch_id = uuid.uuid4().hex
            self._append(file, {"event": "reserve", "batch_id": batch_id,
                                "sealed": True, "phase": "final", "purpose": purpose,
                                "seeds": seeds})
        return batch_id, seeds

    def commit(self, batch_id):
        """Record completion; reserved seeds remain burned even without commit."""
        with self._locked() as file:
            batches, _, _ = self._read(file)
            if batch_id not in batches or batches[batch_id]:
                raise ValueError("unknown or already committed batch")
            self._append(file, {"event": "commit", "batch_id": batch_id})
