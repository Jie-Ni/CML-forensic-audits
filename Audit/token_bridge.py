"""Compare path and decision-scale components without selecting a known teacher."""

from pathlib import Path
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

root = Path(__file__).resolve().parent
w = Path(os.environ.get("CML_OUT", str(root / "rebuilt")))
x = pd.read_csv(w / "student_derived.csv", low_memory=False, float_precision="round_trip")
s = (
    x.query(
        "panel=='gsm' and decoder=='T0.6' and reference_condition=='verified' and history!='Answer'"
    )
    .set_index("student_id")
    .sort_index()
)
terms = pd.read_csv(w / "token_terms.csv", index_col="student_id", float_precision="round_trip")
terms = terms.loc[s.index]
assert len(s) == 4780 and s.index.is_unique and (s.lead == terms.lead).all()
assert np.allclose(s.D, terms.D, atol=1e-12, rtol=0)
s = s.join(terms.drop(columns=["D", "lead"]))
for c in "QIL":
    assert np.allclose(s["r_" + c], s["e_" + c] + s["k_" + c], atol=1e-12, rtol=0)
s["A_max"] = s[["A_Q", "A_I", "A_L"]].max(axis=1)
s["K_max"] = s[["K_Q", "K_I", "K_L"]].max(axis=1)
assert np.allclose(s.E + s.K_max, s.A_max, rtol=0, atol=1e-10)
test = s[s.split == "test"]
cal = s[s.split == "calibration"]
y = test.history.isin(list("QIL")).values
components = ["E", "K_max", "A_max", "e_win", "k_win", "D", "e_max", "k_max"]
assert y.sum() == 300 and len(test) == 3300
rows = []
for name in components:
    t = max(np.sort(a[name].values)[-2] for _, a in cal.groupby("history"))
    v = test[name].values
    count = y.sum()
    auc = (rankdata(v)[y].sum() - count * (count + 1) / 2) / (count * (len(v) - count))
    rows.append(
        dict(
            component=name,
            AUROC=auc,
            cutoff=t,
            tp=sum(v[y] > t),
            fp=sum(v[~y] > t),
            mean_exposed=v[y].mean(),
            mean_controls=v[~y].mean(),
        )
    )
pd.DataFrame(rows).to_csv(w / "component_ranks.csv", index=False)
rep = 20000
rng = np.random.default_rng(27766)


def resample(a: np.ndarray) -> np.ndarray:
    result = np.zeros((rep, a.shape[1]))
    for i in range(0, rep, 500):
        indices = rng.integers(len(a), size=(500, len(a)))
        result[i : i + 500] = a[indices].mean(axis=1)
    return result


rows = []
for source, layer in [("I", "short_I"), ("Q", "long_Q"), ("L", "long_L")]:
    a = test.loc[test.history == source, components].to_numpy()
    a_draw = resample(a)
    for h in ["Self", "Reward", "Outside", "Public"]:
        b = test.loc[(test.history == h) & (test.stratum == layer), components].to_numpy()
        assert len(a) == 100 and len(b) == 200
        observed = a.mean(axis=0) - b.mean(axis=0)
        delta = a_draw - resample(b)
        assert np.allclose(delta[:, 3] + delta[:, 4], delta[:, 5], atol=1e-12, rtol=0)
        record = dict(source=source, control=h, stratum=layer)
        for j, col in enumerate(components):
            record[col] = observed[j]
            record[col + "_lo"], record[col + "_hi"] = np.percentile(delta[:, j], [2.5, 97.5])
            v = np.concatenate([a[:, j], b[:, j]])
            record[col + "_auc"] = (rankdata(v)[: len(a)].sum() - len(a) * (len(a) + 1) / 2) / (
                len(a) * len(b)
            )
        rows.append(record)
pd.DataFrame(rows).to_csv(w / "matched_token_terms.csv", index=False)
print("Token decomposition complete", flush=True)
