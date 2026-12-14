"""Recompute the GSM8K source-removal and cross-scorer diagnostics from archived rows."""

from __future__ import annotations
import argparse
import csv
from itertools import product
from pathlib import Path
import numpy as np
from archived_scores import BASE, T, ROOT, read_scores

C = "QIL"
GROUP = {"suspect": "Q", "ctrlLlama": "L", "ctrlInst": "I", "ctrlC": "H"}


def export(dest: Path, name: str, rows: list[dict]) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def records(dest: Path) -> None:
    data = read_scores(ROOT / "archive")
    names = sorted({s for t, s, q in data if t == "GSM8K" and not s.startswith("ctrlA")})
    refs = sorted({s for t, s, q in data if t == "GSM8K" and s.startswith("ctrlA")})
    assert len(names) == 12 and len(refs) == 3
    sources = {s: GROUP[s.split("_")[0]] for s in names}
    d, ref = {}, {}
    units = ("token", "path")
    rows = []
    for s in names:
        qs = sorted(
            (q for (t, a, q), v in data.items() if t == "GSM8K" and a == s and len(v) == 4),
            key=lambda x: int(x.split("-")[1]),
        )

        def grid(student: str) -> np.ndarray:
            return np.array([[data["GSM8K", student, q][c][:2] for c in (*T, BASE)] for q in qs])

        ref[s] = np.stack([grid(r) for r in refs])
        d[s] = grid(s) - ref[s].mean(axis=0)
        for q, line in zip(qs, d[s]):
            rows.append(
                dict(
                    student=s,
                    source=sources[s],
                    question=q,
                    **{
                        c + "_" + u: line[j, k]
                        for j, c in enumerate("QILB")
                        for k, u in enumerate(units)
                    },
                )
            )
    assert len(rows) == 2399
    export(dest, "matched_rows", rows)
    human = [s for s in names if sources[s] == "H"]
    summary = []
    for s in names:
        mat = d[s][:, :3, 0]
        avg = mat.mean(0)
        path = d[s].mean(0)[:, 1]
        one = []
        for ref_run in ref[s]:
            a = mat + ref[s].mean(0)[:, :3, 0] - ref_run[:, :3, 0]
            one.append(a.mean(0))
        summary.append(
            dict(
                student=s,
                source=sources[s],
                n=len(mat),
                **{c: avg[i] for i, c in enumerate(C)},
                **{c + "_minus_B": path[i] - path[3] for i, c in enumerate(C)},
                Q_minus_L=path[0] - path[2],
                mean_max=mat.max(1).mean(),
                full=avg.max(),
                top=C[avg.argmax()],
                **{r: x.max() for r, x in zip(refs, one)},
            )
        )
    export(dest, "student_checks", summary)
    cuts = []
    omitted = []
    for g in C:
        keep = [j for j, c in enumerate(C) if c != g]
        neg = np.array([d[s][:, keep, 0].mean(0).max() for s in human])
        # Diagnostic only. Three controls have rank resolution 1/4.
        for s in names:
            if sources[s] != g:
                continue
            mat = d[s][:, keep, 0]
            val = mat.mean(0)
            top = C[keep[val.argmax()]]
            p = (1 + int(sum(neg >= val.max()))) / 4
            rival_limit = max(
                d[x][:, C.index(top), 0].mean() for x in names if sources[x] not in (g, top)
            )
            omitted.append(
                dict(
                    student=s,
                    source=g,
                    n=len(mat),
                    remaining="".join(C[i] for i in keep),
                    winner=top,
                    D=val.max(),
                    max_control=neg.max(),
                    rank=p,
                    rival_limit=rival_limit,
                    above_rivals=int(val.max() > max(neg.max(), rival_limit)),
                    above_zero=int(val.max() > 0),
                    above_controls=int(val.max() > neg.max()),
                    wrong_at_zero=int(sum(mat.max(1) > 0)),
                    sibling_at_zero=sum(
                        int(v.max() > 0 and {g, C[keep[v.argmax()]]} == {"Q", "L"}) for v in mat
                    ),
                )
            )
        for a in (g, "all"):
            col = list(range(3)) if a == "all" else keep
            for k, s in enumerate(human):
                su = sorted(n for n in names if sources[n] == g)[k]
                train = [v for v in human if v != s]

                def best(n: str) -> np.ndarray:
                    return d[n][:, col, 0].max(1)

                cut = np.quantile(np.concatenate([best(h) for h in train]), 0.99, method="linear")
                f = best(s)
                p = best(su)
                cuts.append(
                    dict(
                        source=g,
                        removed=a if a != "all" else "none",
                        test_control=s,
                        test_student=su,
                        cutoff=cut,
                        negatives=len(f),
                        positive_source_rows=len(p),
                        fp=int(sum(f > cut)),
                        wrong_or_flag=int(sum(p > cut)),
                        above_zero=int(sum(p > 0)),
                    )
                )
    export(dest, "removed", omitted)
    export(dest, "rotation", cuts)
    intervals = []
    draws = np.asarray(list(product(range(3), repeat=9)))
    draws += np.repeat([0, 3, 6], 3)
    metrics = []
    for condition in ["none", "removed"]:
        group = [r for r in cuts if (r["removed"] == "none") == (condition == "none")]
        assert len(group) == 9
        flags = np.asarray([r["wrong_or_flag"] for r in group])
        denom = np.asarray([r["positive_source_rows"] for r in group])
        value = flags[draws].sum(axis=1) / denom[draws].sum(axis=1)
        metrics.append((condition, flags.sum() / denom.sum(), value))
    metrics.append(("paired_drop", metrics[0][1] - metrics[1][1], metrics[0][2] - metrics[1][2]))
    for condition, estimate, values in metrics:
        lo, hi = np.quantile(values, [0.025, 0.975], method="inverted_cdf")
        intervals.append(
            dict(condition=condition, estimate=estimate, low=lo, high=hi, draws=len(values))
        )
    export(dest, "conditional_intervals", intervals)
    totals = []
    for g in "QILH":
        for c, j in zip(C, range(3)):
            a = [d[s][:, j, 0] for s in names if sources[s] == g]
            u = np.array([r.mean() for r in a])
            v = np.hstack(a)
            rows0 = dict(
                source=g,
                scorer=c,
                student_mean=u.mean(),
                student_sd=u.std(ddof=1),
                student_positive=int(sum(u > 0)),
                trace_positive=int(sum(v > 0)),
                n=len(v),
            )
            totals.append(rows0)
    export(dest, "sign_by_source", totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    records(p.parse_args().output)
