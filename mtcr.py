"""Task profiles and calibrated decisions (Table XIV)."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Profile:
    mean: np.ndarray
    scale: np.ndarray

    def transform(self, contrasts: np.ndarray) -> np.ndarray:
        """Eq. (6). Input axes are student, teacher, view. Return one Z per student and teacher."""
        x = np.asarray(contrasts, dtype=float)
        if x.ndim != 3 or x.shape[1:] != self.mean.shape or not np.isfinite(x).all():
            raise ValueError("Incomplete teacher-by-view panel. Withhold attribution.")
        return ((x - self.mean) / self.scale).mean(axis=-1)


def fit(groups: Mapping[str, np.ndarray]) -> Profile:
    """Fit on equal-sized, disjoint groups trained without any candidate."""
    blocks = [np.asarray(v, dtype=float) for v in groups.values()]
    if not blocks or any(v.ndim != 3 or v.shape != blocks[0].shape for v in blocks):
        raise ValueError("Expected equally sized student-by-teacher-by-view arrays.")
    x = np.concatenate(blocks, axis=0)
    if x.shape[0] < 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("Incomplete fitting data. Withhold attribution.")
    scale = x.std(axis=0, ddof=1)
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Undefined scale. Withhold attribution.")
    return Profile(x.mean(axis=0), scale)


def tail(value: float | np.ndarray, groups: Mapping[str, np.ndarray]) -> float | np.ndarray:
    """Largest plus-one upper-tail rank across calibration groups."""
    if not groups or not np.isfinite(value).all():
        raise ValueError("Missing groups or invalid score.")
    ranks = []
    for scores in groups.values():
        x = np.asarray(scores, dtype=float)
        if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
            raise ValueError("Expected a finite score per calibration student.")
        high = len(x) - np.searchsorted(np.sort(x), value, side="left")
        ranks.append((1 + high) / (1 + len(x)))
    result = np.max(ranks, axis=0)
    return float(result) if np.ndim(result) == 0 else result


def decide(
    d: float,
    z: Mapping[str, float],
    set_groups: Mapping[str, np.ndarray],
    teacher_groups: Mapping[str, Mapping[str, np.ndarray]],
    alpha: float = 0.01,
    *,
    negative_groups: frozenset[str],
    original_roster: frozenset[str],
) -> tuple[float, dict[str, float], str | None]:
    """Return set p, per-teacher p and the unique passing leader, or None for abstention."""
    if not 0 < alpha < 1 or not z or z.keys() != teacher_groups.keys():
        raise ValueError("Supply a valid level and calibration groups for each candidate.")
    if (
        not negative_groups
        or set(set_groups) != negative_groups
        or negative_groups & original_roster
    ):
        raise ValueError("Set controls must match the prespecified candidate-free histories.")
    if not z.keys() <= original_roster:
        raise ValueError("The candidate list exceeds the registered roster.")
    for c, groups in teacher_groups.items():
        required = negative_groups | (original_roster - {c})
        if set(groups) != required:
            raise ValueError("Missing or unexpected teacher-negative group. Withhold attribution.")
    set_p = tail(d, set_groups)
    p = {c: tail(score, teacher_groups[c]) for c, score in z.items()}
    leaders = [c for c, score in z.items() if score == max(z.values())]
    passing = [c for c, value in p.items() if value <= alpha / len(z)]
    named = set_p <= alpha and len(leaders) == 1 and passing == leaders
    return set_p, p, leaders[0] if named else None
