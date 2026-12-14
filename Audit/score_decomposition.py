"""Recompute Table XI and the same-family two-sided comparison from archived scores."""

from __future__ import annotations

import json
from itertools import product

import numpy as np
from scipy.stats import rankdata

from archived_scores import BASE, ROOT, T, aggregate, read_scores


def contrasts(data: dict, panel: str) -> dict:
    """Return per-token base cross-entropies and the three candidate residuals."""
    _, students, _ = aggregate(data, panel)
    ref = {s for t, s, q in data if t == panel and s.startswith("ctrlA")}
    out = {}
    for student, record in students.items():
        qs = sorted(
            q for (t, s, q), row in data.items() if t == panel and s == student and len(row) == 4
        )
        if len(qs) != record["n"]:
            raise ValueError("Incomplete student path.")
        ref_ce = -np.mean([data[panel, s, q][BASE][0] for s in sorted(ref) for q in qs])
        stu_ce = -np.mean([data[panel, student, q][BASE][0] for q in qs])
        base = record["base_difference"]
        residual = np.array(record["token_scores"]) - base
        if not np.allclose([ref_ce - stu_ce, residual[1]], [base, record["teacher14_minus_base"]]):
            raise ValueError("Inconsistent per-token contrasts.")
        out[student] = {
            "base_nll_reference": float(ref_ce),
            "base_nll_student": float(stu_ce),
            "base_contrast": base,
            "residuals_Q_I_L": residual.tolist(),
        }
    return out


def _auc(x: np.ndarray, y: np.ndarray) -> float:
    ranks = rankdata(np.concatenate((x, y)), method="average")
    return float((ranks[: len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))


def two_sided(data: dict) -> dict:
    """Score each GSM8K control student with the other two as the reference group."""
    surplus = {}
    for (task, student, q), row in sorted(data.items()):
        if task == "GSM8K" and student.startswith(("ctrlC", "ctrlInst")):
            surplus.setdefault(student, []).append([row[c][0] - row[BASE][0] for c in T])
    neg = sorted(s for s in surplus if s.startswith("ctrlC"))
    pos = sorted(s for s in surplus if s.startswith("ctrlInst"))
    if len(neg) != 3 or len(pos) != 3 or any(len(v) != 200 for v in surplus.values()):
        raise ValueError("Unexpected student panel.")
    folds = {}
    auc = np.zeros((3, 3))
    raw = np.zeros_like(auc)
    for j, held in enumerate(neg):
        train = np.concatenate([surplus[s] for s in neg if s != held])
        center, scale = train.mean(axis=0), train.std(axis=0, ddof=1)
        if not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("Invalid control scale.")
        z = {s: np.abs((surplus[s] - center) / scale).max(axis=1) for s in pos + [held]}
        u = {s: np.abs(surplus[s]).max(axis=1) for s in pos + [held]}
        for i, student in enumerate(pos):
            auc[i, j] = _auc(z[student], z[held])
            raw[i, j] = _auc(u[student], u[held])
        folds[held] = {
            "center": center.tolist(),
            "sample_sd": scale.tolist(),
            "auc": float(auc[:, j].mean()),
        }
    draws = list(product(range(3), repeat=3))
    estimates = [auc[np.ix_(x, y)].mean() for x in draws for y in draws]
    return {
        "held_out": folds,
        "uncentered_auc": float(raw.mean()),
        "centered_mean_auc": float(auc.mean()),
        "fixed_fit_student_percentiles": np.quantile(
            estimates, [0.025, 0.975], method="inverted_cdf"
        ).tolist(),
    }


def report() -> dict:
    data = read_scores(ROOT / "archive")
    return {
        "contrasts": {task: contrasts(data, task) for task in ("GSM8K", "MATH")},
        "same_family_GSM8K": two_sided(data),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
