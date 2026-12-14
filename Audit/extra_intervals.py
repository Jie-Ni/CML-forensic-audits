"""Supplement the response intervals with the paired reference-swap and rotation checks."""

import os
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import archived_scores as a
import figure_values as fv

root = Path(__file__).resolve().parent
w = Path(os.environ.get("CML_OUT", str(root / "rebuilt")))
w.mkdir(exist_ok=True, parents=True)
data = a.read_scores(root / "archive")
results = []
suffix = ["", "_s1", "_s2"]


def one(source: str, reference: str, tag: str, scorer: str) -> np.ndarray:
    return np.array(
        [
            v[scorer][0] - data[task, reference + tag, q][scorer][0]
            for (task, key, q), v in data.items()
            if task == "GSM8K"
            and key == source + tag
            and scorer in v
            and scorer in data[task, reference + tag, q]
        ]
    )


indices = np.array(list(product(range(3), repeat=3)))
for teacher, group, label in zip(a.T, a.GROUPS[:3], a.NAMES):
    for ref, negative in [("ctrlA", "ctrlC"), ("ctrlC", "ctrlA")]:
        x = [one(group, ref, s, teacher) for s in suffix]
        y = [one(negative, ref, s, teacher) for s in suffix]
        wins = a._auc_matrix(x, y)
        n = np.array(list(map(len, x)))
        m = np.array(list(map(len, y)))

        def auroc(ix: np.ndarray) -> float:
            return wins[np.ix_(ix, ix)].sum() / (2 * n[ix].sum() * m[ix].sum())

        obj = auroc(np.arange(3))
        low, high = np.quantile(
            [auroc(idx) for idx in indices], [0.025, 0.975], method="inverted_cdf"
        )
        results.append(
            dict(
                source=label,
                reference=ref,
                controls=negative,
                npos=n.sum(),
                nneg=m.sum(),
                auc=obj,
                lo=low,
                hi=high,
            )
        )
for z, t in zip(results, fv.paired_reference(data)):
    assert abs(z["auc"] - t["auc"]) < 1e-12
pd.DataFrame(results).to_csv(w / "paired_runs.csv", index=False)
a0 = pd.read_csv(w / "mtcr_assignments.csv", keep_default_na=False)
b = a0[a0.variant.eq("Full") & a0.source.isin(["Q", "L"])].pivot(
    index="student_id", columns=["unit", "blocks"], values="forced_correct"
)
out = []
for u in ["token", "path", "character"]:
    good = b[(u, 16)] & ~b[(u, 1)]
    bad = b[(u, 1)] & ~b[(u, 16)]
    out.append(
        dict(
            unit=u,
            students=len(good),
            corrected=good.sum(),
            lost=bad.sum(),
            two_sided=(
                binomtest(int(good.sum()), int(good.sum() + bad.sum())).pvalue
                if (good | bad).any()
                else 1.0
            ),
        )
    )
pd.DataFrame(out).to_csv(w / "view_pairs.csv", index=False)
print("Paired reference intervals and view tests complete.")
