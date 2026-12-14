"""Checks requested for student inference, normalization, query budgets and abstention."""

import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import beta

import archived_scores as a

ARCH = Path(__file__).resolve().parent / "archive"
TASK = "GSM8K"


def _rows(filename: str) -> list[dict]:
    with (ARCH / filename).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def _interval(hits: int, n: int) -> list[float]:
    return [
        float(beta.ppf(0.025, hits, n - hits + 1)) if hits else 0.0,
        float(beta.ppf(0.975, hits + 1, n - hits)) if hits < n else 1.0,
    ]


def _student_test(pos: list, neg: list) -> dict:
    z = np.array(pos + neg)

    def summary(ids: tuple) -> float:
        ix = np.isin(np.arange(len(z)), ids)
        dif = z[ix, None] - z[~ix][None, :]
        return float(np.mean((dif > 0) + 0.5 * (dif == 0)))

    vals = np.array([summary(ids) for ids in combinations(range(len(z)), len(pos))])
    tp, fp = (int((np.asarray(v) > 0).sum()) for v in (pos, neg))
    return dict(
        tp=tp,
        fp=fp,
        exposed=len(pos),
        controls=len(neg),
        tpr_interval=_interval(tp, len(pos)),
        fpr_interval=_interval(fp, len(neg)),
        auc=float(vals[0]),
        as_extreme=int(sum(vals >= vals[0])),
        allocations=len(vals),
    )


def _all_students(data: dict) -> dict:
    scores, students, _ = a.aggregate(data, TASK)
    neg = [s for s in scores if s.startswith("ctrlC")]
    pos = [s for s in scores if s not in neg]
    test = {}
    for key in ("max_of_means", "mean_of_maxima"):
        get = lambda ls: [students[s][key] for s in ls]
        test[key] = {
            g: _student_test(get([s for s in pos if s.startswith(g)]), get(neg))
            for g in (*a.GROUPS[:3], "")
        }
    result = {}
    wt, multiplicity = a._weights()
    m = next(i for i, row in enumerate(wt) if (row == 1).all())
    seq = [s for g in a.GROUPS for s in sorted(scores) if s.startswith(g)]
    for method in ["surplus", "two_sided", "matched", "raw"]:

        def values(s: str) -> np.ndarray:
            if method == "two_sided":
                return np.array(
                    [
                        max(abs(z[c][0] - z[a.BASE][0]) for c in a.T)
                        for (t, u, q), z in data.items()
                        if t == TASK and u == s and len(z) == 4
                    ]
                )
            return scores[s][method]

        ps, ns = [values(s) for s in seq[:9]], [values(s) for s in seq[9:]]
        wins = a._auc_matrix(ps, ns)
        wn = wt[:, 9:]
        block = {}
        for label, cols in [("all", slice(0, 9)), ("same", slice(3, 6))]:
            wp = wt[:, :9][:, cols]
            auc = ((wp @ wins[cols]) * wn).sum(1) / (
                2 * (wp @ np.array([len(z) for z in ps])[cols]) * 600
            )
            block[label] = [float(auc[m]), a._percentiles(auc, multiplicity)]
        cuts = [
            np.quantile(np.concatenate([v for j, v in enumerate(ns) if j != k]), 0.99)
            for k in range(3)
        ]
        block["trace_folds"] = [
            dict(
                trained=int(sum(sum(v > c) for j, v in enumerate(ns) if j != k)),
                left_out=int(sum(ns[k] > c)),
            )
            for k, c in enumerate(cuts)
        ]
        result[method] = block
    return {"sign_and_permutation": test, "trace_comparison": result}


def budget(data: dict) -> list[dict]:
    """Use the same 199 complete questions for every student and every window width."""
    scores, _, _ = a.aggregate(data, TASK)
    ids = [s for g in a.GROUPS for s in sorted(scores) if s.startswith(g)]
    questions = sorted({q for t, s, q in data if t == TASK}, key=lambda q: int(q.split("-")[-1]))
    qs = [q for q in questions if all(len(data[TASK, s, q]) == 4 for s in ids)]
    assert len(qs) == 199
    values = np.array([[[data[TASK, s, q][c][0] for c in a.T] for q in qs] for s in ids])
    ref = np.array(
        [
            [[data[TASK, s, q][c][0] for c in a.T] for q in qs]
            for s in ["ctrlA", "ctrlA_s1", "ctrlA_s2"]
        ]
    ).mean(0)
    matched = values - ref

    def grid(k: int) -> np.ndarray:
        starts = np.arange(199 if k < 199 else 1)[:, None]
        idx = (starts + np.arange(k)[None, :]) % 199
        return matched[:, idx, :].mean(2)

    rows = []
    for k in [10, 20, 50, 100, 199]:
        x = grid(k)
        for index in [0, 2]:
            group = x[3 * index : 3 * index + 3]
            diff = group.max(2)[:, None, :] - x[9:].max(2)[None, :, :]
            assert np.all(diff != 0)
            rows.append(
                dict(
                    questions=k,
                    source=a.NAMES[index],
                    cases=int(group.shape[1] * 3),
                    rank_wins=int((diff > 0).sum()),
                    rank_pairs=diff.size,
                    above_zero=int((group.max(2) > 0).sum()),
                    correct=int((group.argmax(2) == index).sum()),
                    human_above_zero=int((x[9:].max(2) > 0).sum()),
                )
            )
    return rows


def replay_triage(data: dict) -> dict:
    """Reconstruct the archived single-reference rule, including its actual zero threshold."""
    values = {(s, q): {c: v[0] for c, v in d.items()} for (t, s, q), d in data.items() if t == TASK}
    for row in _rows("extra_scorers.csv"):
        assert float(row["mean_lp"]) == float(row["sum_lp"]) / int(row["n_assistant_tokens"])
        values[row["student_id"], row["question_id"]][row["scorer"]] = float(row["mean_lp"])
    stats = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
    seen = set()
    for row in _rows("triage_log.csv"):
        s = (
            row["student_id"]
            .replace("_base", "")
            .replace("_ref", "")
            .replace("_r1", "")
            .replace("_qwen", "")
        )
        q = row["trace_id"]
        cond = row["condition"]
        key = cond, s, q
        assert key not in seen
        seen.add(key)
        group, _, suffix = s.partition("_")
        reference = "ctrlA" + ("_" + suffix if suffix else "")
        truth = dict(zip(a.GROUPS[:3], a.T)).get(group, "none")
        assert truth == row["true_teacher"]
        candidates = set(a.T)
        if cond == "source_teacher_absent":
            candidates.discard(truth)
        if cond == "sibling_teacher_absent" and truth in (a.T[0], a.T[2]):
            candidates.discard(a.T[2] if truth == a.T[0] else a.T[0])
        if cond == "unrelated_capable_teacher_present":
            candidates.update([a.BASE, "qwen2.5-3b", "qwen2.5-1.5b"])
        assert set(row["candidate_set"].split(",")) == candidates
        scored = {
            c: values[s, q][c] - values[reference, q][c] for c in candidates if c in values[s, q]
        }
        best = max(scored.values())
        assert abs(best - float(row["score_cml"])) < 1e-12
        assert float(row["abstention_threshold_ctrlC_99pct"]) == 0
        abstain = best <= 0
        assert abstain == (row["abstained"] == "True")
        if not abstain:
            assert scored[row["pred_teacher"]] == best
        arr = stats[cond][s]
        arr[0] += 1
        arr[1] += int(abstain)
        arr[2] += int(not abstain and truth != row["pred_teacher"])
        arr[3] += int(len(candidates) != len(scored))
    assert len(seen) == 12000
    return stats


def report() -> dict:
    data = a.read_scores(ARCH)
    return {**_all_students(data), "windows": budget(data), "triage": replay_triage(data)}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
