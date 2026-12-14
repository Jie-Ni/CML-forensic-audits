"""Reconstruct the values in the original detection and paired reference panels from the retained score records."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import archived_scores as a

ROOT = Path(__file__).resolve().parent


def paired_reference(data: dict) -> list[dict]:
    """Use the corresponding run for the reference and the named scorer for all three roles."""
    output = []
    for teacher, group, name in zip(a.T, a.GROUPS[:3], a.NAMES):
        for ref, negative in [("ctrlA", "ctrlC"), ("ctrlC", "ctrlA")]:

            def values(cohort: str) -> np.ndarray:
                return np.array(
                    [
                        z[teacher][0] - data[task, ref + s[len(cohort) :], q][teacher][0]
                        for (task, s, q), z in data.items()
                        if task == "GSM8K" and s.startswith(cohort) and teacher in z
                    ]
                )

            x, y = values(group), values(negative)
            assert len(y) == 600 and not np.any(y == 0)
            auc = a._auc_matrix([x], [y])[0, 0] / (2 * x.size * y.size)
            output.append(
                dict(
                    source=name,
                    reference=ref,
                    negative=negative,
                    n_pos=len(x),
                    n_neg=len(y),
                    auc=float(auc),
                    fp_zero=int(sum(y > 0)),
                )
            )
        assert output[-1]["fp_zero"] + output[-2]["fp_zero"] == 600
    return output


def by_stratum(data: dict, task: str) -> list[dict]:
    """Preserve each whole student and refit each descriptive trace cutoff on resampling."""
    scores, _, _ = a.aggregate(data, task)
    ids = [s for g in a.GROUPS for s in sorted(scores) if s.split("_")[0] == g]
    m = len(ids) // 4
    weights, freq = a._weights() if m == 3 else (np.ones((1, 4), int), np.ones(1, int))
    baseline = np.flatnonzero((weights == 1).all(1)).item()
    labels = np.repeat(np.arange(3), m)
    wn = weights[:, 3 * m :]
    output = []
    for method in ("surplus", "matched"):
        negative = [scores[s][method] for s in ids[3 * m :]]
        nneg = wn @ np.array([len(v) for v in negative])
        above = wn @ np.array([sum(v > 0) for v in negative])
        cuts = {}
        for counts in np.unique(wn, axis=0):
            sample = np.concatenate([np.tile(v, i) for v, i in zip(negative, counts)])
            cuts[tuple(counts)] = float(np.quantile(sample, 0.99, method="linear"))
        cutoff = np.array([cuts[tuple(w)] for w in wn])
        for label, mask in [("all", labels >= 0), ("cross", labels != 1), ("same", labels == 1)]:
            wp = weights[:, : 3 * m][:, mask]
            positive = [scores[s][method] for s, keep in zip(ids, mask) if keep]
            npos = wp @ np.array([len(v) for v in positive])
            pairs = a._auc_matrix(positive, negative)
            auc = np.sum((wp @ pairs) * wn, axis=1) / (2 * npos * nneg)
            row = dict(
                task=task,
                method=method,
                subset=label,
                n_pos=int(npos[baseline]),
                n_neg=int(nneg[baseline]),
                auc=float(auc[baseline]),
            )
            if m == 3:
                hits = np.stack(
                    [len(v) - np.searchsorted(np.sort(v), cutoff, "right") for v in positive],
                    axis=1,
                )
                tp = np.sum(wp * hits, axis=1)
                row.update(
                    auc_range=a._percentiles(auc, freq),
                    tp=int(tp[baseline]),
                    tp_range=a._percentiles(tp / npos, freq),
                    fp=int(sum(sum(v > cutoff[baseline]) for v in negative)),
                    cutoff=float(cutoff[baseline]),
                    fp_zero=int(above[baseline]),
                    fp_zero_range=a._percentiles(above / nneg, freq),
                )
            output.append(row)
    return output


def export_curves(data: dict, folder: Path) -> None:
    """Export the scatter and empirical ROC coordinates without modifying the input files."""
    scores, _, _ = a.aggregate(data, "GSM8K")
    rows = []
    excluded = 0
    for (task, student, q), values in sorted(data.items()):
        if task != "GSM8K" or student not in scores:
            continue
        if any(t not in values for t in (*a.T, a.BASE)):
            excluded += 1
            continue
        refs = [data[task, ref, q] for ref in ("ctrlA", "ctrlA_s1", "ctrlA_s2")]
        matched = max(values[t][0] - a.mean(r[t][0] for r in refs) for t in a.T)
        surplus = max(values[t][0] - values[a.BASE][0] for t in a.T)
        rows.append((student, q, int(not student.startswith("ctrlC")), surplus, matched))
    assert excluded == 1 and len(rows) == 2399
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "figure2_points.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["student_id", "question_id", "exposed", "surplus", "matched"])
        writer.writerows(rows)
    with (folder / "figure2_roc.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "threshold_inclusive", "fp", "tp", "fpr", "tpr"])
        for k, method in [(3, "surplus"), (4, "matched")]:
            v = np.array([row[k] for row in rows])
            y = np.array([row[2] for row in rows], dtype=bool)
            for t in np.r_[np.inf, np.unique(v)[::-1], -np.inf]:
                fp = int(sum(v[~y] >= t))
                tp = int(sum(v[y] >= t))
                writer.writerow([method, t, fp, tp, fp / 600, tp / 1799])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Optional directory for point and curve tables")
    args = parser.parse_args()
    data = a.read_scores(ROOT / "archive")
    result = {
        "reference": paired_reference(data),
        "strata": by_stratum(data, "GSM8K") + by_stratum(data, "MATH"),
    }
    if args.export:
        export_curves(data, args.export)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
