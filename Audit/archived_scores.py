"""Reproduce descriptive results from the included historical scores. No model calls."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from itertools import combinations_with_replacement, product
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = "qwen2.5-7b"
T = ("r1-distill-qwen-32b", "qwen2.5-14b", "r1-distill-llama-8b")
NAMES = ("R1-Qwen", "Qwen-14B", "R1-Llama")
GROUPS = ("suspect", "ctrlInst", "ctrlLlama", "ctrlC")
METHODS = ("surplus", "length", "base", "raw", "matched")


def _records(file: Path) -> list[dict[str, str]]:
    with file.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_scores(folder: Path) -> dict:
    """Read complete and partial score records. Never impute a missing path."""
    rows = _records(folder / "score_rows.csv")
    manifest = _records(folder / "score_files.csv")
    sizes = {(x["panel"], x["student_id"], x["scorer"]): int(x["rows"]) for x in manifest}
    if len(manifest) != len(sizes) or len(sizes) != 80:
        raise ValueError("Duplicate or missing manifest entry")
    seen = Counter()
    data = defaultdict(dict)
    for row in rows:
        task, s, q, c = (row[k] for k in ("panel", "student_id", "question_id", "scorer"))
        x, y, n = float(row["mean_lp"]), float(row["sum_lp"]), int(row["n_assistant_tokens"])
        if n <= 0 or not math.isfinite(y) or x != y / n or c in data[task, s, q]:
            raise ValueError("Invalid record, denominator or duplicated key")
        data[task, s, q][c] = (x, y, n)
        seen[task, s, c] += 1
    if dict(seen) != sizes:
        raise ValueError("Manifest and scores differ")
    return data


def aggregate(data: dict, task: str) -> tuple[dict, dict, list]:
    """Join by panel, student, question and scorer. Average recorded reference runs."""
    ids = sorted({s for t, s, q in data if t == task})
    questions = sorted({q for t, s, q in data if t == task})
    ref = [s for s in ids if s.startswith("ctrlA")]
    if not len(questions) == 200 or len(ref) != {"GSM8K": 3, "MATH": 1}[task]:
        raise ValueError("Unexpected panel or reference count")
    cache = {}
    for q in questions:
        for c in T + (BASE,):
            for j in (0, 1):
                cache[q, c, j] = mean(data[task, s, q][c][j] for s in ref)
    scores = {}
    summary = {}
    partial = []
    for s in ids:
        if s in ref:
            continue
        qs = []
        for q in questions:
            missing = [c for c in T + (BASE,) if c not in data.get((task, s, q), {})]
            if missing:
                partial.append([s, q, missing])
            else:
                qs.append(q)

        def values(j: int) -> np.ndarray:
            return np.array([[data[task, s, q][c][j] for c in T + (BASE,)] for q in qs])

        def reference(j: int) -> np.ndarray:
            return np.array([[cache[q, c, j] for c in T + (BASE,)] for q in qs])

        teacher = values(0)[:, :3]
        base = values(0)[:, 3]
        deltas = values(0) - reference(0)
        path = values(1) - reference(1)
        matched = deltas[:, :3]
        length = values(2)[:, 3]
        scores[s] = {
            "surplus": (teacher - base[:, None]).max(1),
            "length": length,
            "base": base,
            "raw": teacher.max(1),
            "matched": matched.max(1),
        }
        summary[s] = {
            "n": len(qs),
            "mean_length": float(length.mean()),
            "mean_of_maxima": float(matched.max(1).mean()),
            "max_of_means": float(matched.mean(0).max()),
            "winner": NAMES[matched.mean(0).argmax()],
            "raw_winner": NAMES[teacher.mean(0).argmax()],
            "path_winner": NAMES[path[:, :3].mean(0).argmax()],
            "token_scores": matched.mean(0).tolist(),
            "path_scores": path[:, :3].mean(0).tolist(),
            "base_difference": float(deltas[:, 3].mean()),
            "teacher14_minus_base": float((deltas[:, 1] - deltas[:, 3]).mean()),
        }
    return scores, summary, partial


def _weights() -> tuple[np.ndarray, np.ndarray]:
    choices = list(combinations_with_replacement(range(3), 3))
    powers = np.array([[c.count(i) for i in range(3)] for c in choices], dtype=np.int64)
    mult = np.array([6 // math.prod(math.factorial(z) for z in row) for row in powers])
    index = np.array(list(product(range(len(choices)), repeat=4)))
    return powers[index].reshape(-1, 12), mult[index].prod(axis=1)


def _percentiles(values: np.ndarray, counts: np.ndarray) -> list[float]:
    order = np.argsort(values)
    cdf = np.cumsum(counts[order])
    ranks = [(int(cdf[-1]) * j + 39) // 40 for j in (1, 39)]
    return values[order[np.searchsorted(cdf, ranks)]].tolist()


def _auc_matrix(pos: list, neg: list) -> np.ndarray:
    """Twice the number of concordant pairs, with ties given one point."""
    ordered = [np.sort(x) for x in neg]
    return np.array(
        [
            [
                int(np.searchsorted(y, x, "left").sum() + np.searchsorted(y, x, "right").sum())
                for y in ordered
            ]
            for x in pos
        ],
        dtype=np.int64,
    )


def panel_results(scores: dict, task: str) -> dict:
    """Enumerate the exact empirical cluster bootstrap distribution on GSM8K."""
    seq = [s for g in GROUPS for s in sorted(scores) if s.split("_")[0] == g]
    m = 3 if task == "GSM8K" else 1
    if len(seq) != 4 * m:
        raise ValueError("Unexpected student strata")
    if m == 3:
        wt, mult = _weights()
        if len(wt) != 10000 or mult.sum() != 3**12:
            raise ValueError("Multiplicity check")
    else:
        wt, mult = np.ones((1, 4), dtype=int), np.ones(1, dtype=int)
    wp, wn = wt[:, : 3 * m], wt[:, 3 * m :]
    observed = np.flatnonzero((wt == 1).all(1)).item()

    def describe(values: np.ndarray) -> dict:
        return {
            "estimate": float(values[observed]),
            "percentile_95": _percentiles(values, mult) if m == 3 else None,
        }

    output = {}
    vectors = {}
    flags = {}
    by_source = {}
    for method in METHODS:
        pos = [scores[s][method] for s in seq[: 3 * m]]
        neg = [scores[s][method] for s in seq[3 * m :]]
        n_pos = np.array([len(x) for x in pos])
        n_neg = np.array([len(x) for x in neg])
        halfwins = _auc_matrix(pos, neg)
        ans = {}
        for kind, cols in [("all", slice(0, 3 * m)), ("same", slice(m, 2 * m))]:
            num = (wp[:, cols] @ halfwins[cols, :] * wn).sum(axis=1)
            den = 2 * (wp[:, cols] @ n_pos[cols]) * (wn @ n_neg)
            vectors[method, kind] = num / den
            ans[kind] = describe(num / den)
        if m == 3 and method in ("matched", "raw"):
            thresholds = {}
            for counts in np.unique(wn, axis=0):
                ns = np.concatenate([np.tile(x, r) for x, r in zip(neg, counts)])
                thresholds[tuple(counts)] = float(np.quantile(ns, 0.99, method="linear"))
            cut = np.array([thresholds[tuple(c)] for c in wn])

            def tally(x: np.ndarray) -> np.ndarray:
                return len(x) - np.searchsorted(np.sort(x), cut, side="right")

            tp = (np.stack([tally(x) for x in pos], axis=1) * wp).sum(1)
            fp = (np.stack([tally(x) for x in neg], axis=1) * wn).sum(1)
            ans["positive_exceedances"] = int(tp[observed])
            ans["human_exceedances"] = int(fp[observed])
            ans["resubstitution_sensitivity"] = describe(tp / (wp @ n_pos))
            vectors[method, "sensitivity"] = tp / (wp @ n_pos)
            flags[method] = [x > cut[observed] for x in pos + neg]
            for index, key in enumerate(GROUPS[:3]):
                sl = slice(index * m, (index + 1) * m)
                selected = wp[:, sl]
                table = np.stack([tally(x) for x in pos[sl]], axis=1)
                vectors[method, key] = (table * selected).sum(1) / (selected @ n_pos[sl])
        output[method] = ans
    output["matched_minus_raw"] = {
        key: describe(vectors["matched", key] - vectors["raw", key])
        for key in (("all", "same", "sensitivity") if m == 3 else ("all", "same"))
    }
    if m == 3:
        for index, key in enumerate(GROUPS):
            sl = slice(index * m, (index + 1) * m)
            raw, matched = [np.concatenate(flags[k][sl]) for k in ("raw", "matched")]
            fields = {
                "available": len(raw),
                "raw_above": int(raw.sum()),
                "matched_above": int(matched.sum()),
                "gained": int(((~raw) & matched).sum()),
                "lost": int((raw & (~matched)).sum()),
            }
            if index < 3:
                fields.update(
                    {
                        "raw": describe(vectors["raw", key]),
                        "matched": describe(vectors["matched", key]),
                        "matched_minus_raw": describe(
                            vectors["matched", key] - vectors["raw", key]
                        ),
                    }
                )
            by_source[key] = fields
        output["threshold_counts"] = by_source
    return output


def check_summary(task: str, students: dict) -> None:
    for row in _records(ROOT / "student_scores.csv"):
        if row["panel"] != task:
            continue
        x = students[row["student_id"]]
        if x["winner"] != row["max_of_means_winner"] or x["n"] != int(row["complete_responses"]):
            raise ValueError("Student identifier, winner or size differs")
        for key, column, digits in [
            ("mean_length", "mean_base_token_count", 1),
            ("mean_of_maxima", "mean_of_maxima", 4),
            ("max_of_means", "max_of_means", 4),
        ]:
            if abs(x[key] - float(row[column])) > 0.5 * 10 ** (-digits) + 1e-11:
                raise ValueError("Rounded table differs from archived scores")


def report() -> dict[str, Any]:
    data = read_scores(ROOT / "archive")
    ans = {}
    for task in ("GSM8K", "MATH"):
        scores, students, partial = aggregate(data, task)
        check_summary(task, students)
        ans[task] = {
            "partial": partial,
            "students": students,
            "comparisons": panel_results(scores, task),
        }
    return ans


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
