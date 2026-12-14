"""Reallocate controls within strata and refit the two-sided scale and all cutoffs."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
w = Path(os.environ.get("CML_OUT", str(root / "rebuilt")))
groups = ["Human", "Self", "Reward", "Outside", "Public"]
x = pd.read_csv(w / "student_derived.csv", low_memory=False, float_precision="round_trip")
x = x.query(
    "panel=='gsm' and decoder=='T0.6' and reference_condition=='verified' and history!='Answer'"
).set_index("student_id")
z = pd.read_csv(w / "comparison_inputs.csv", float_precision="round_trip", index_col="student_id")
z["CML"] = x.D
z["Raw maximum"] = x[["raw_Q", "raw_I", "raw_L"]].max(axis=1)
z["Length"] = x.base_tokens
original = pd.read_csv(w / "methods.csv", index_col="method")
x = x.sort_index()
z = z.loc[x.index, original.index]
assert z.shape == (4780, 8) and np.isfinite(z.values).all()
neg = x[x.history.isin(groups)].copy()
pos = x[~x.history.isin(groups)]
assert len(pos) == 300 and set(pos.history) == set("QIL") and pos.split.eq("test").all()
assigned = neg.split.eq("calibration").to_numpy()
N = 20000
rng = np.random.default_rng(27765)
cells = []
for _, ind in neg.groupby(["history", "stratum"], dropna=False, sort=True).indices.items():
    take = int(assigned[ind].sum())
    assert (take, len(ind) - take) in [(296, 600), (99, 200), (98, 200)]
    cells.append((ind, take))
assert len(cells) == 13
pools = [np.flatnonzero(neg.history.eq(h)) for h in groups]
assert all(len(ix) == 896 and assigned[ix].sum() == 296 for ix in pools)
scores = z.loc[neg.index].to_numpy().T
positive = np.sort(z.loc[pos.index].to_numpy().T, axis=1)
order = np.stack([ix[np.argsort(-scores[:, ix], axis=1, kind="stable")] for ix in pools], axis=1)
sorted_scores = np.take_along_axis(scores[:, None, :], order, axis=2)
gaps = []
for m, name in enumerate(z):
    for h, ix, rank in zip(groups, pools, order[m]):
        for split, flag in [("calibration", True), ("test", False)]:
            rr = rank[assigned[rank] == flag]
            values = scores[m, rr]
            gaps.append(
                dict(
                    method=name,
                    history=h,
                    split=split,
                    n=len(rr),
                    median=np.median(values),
                    maximum=values[0],
                    second=values[1],
                    third=values[2],
                    fourth=values[3],
                    minimum=values[-1],
                    above_original=int(
                        (
                            values
                            > max(
                                scores[m, pool[assigned[pool]]][
                                    np.argsort(scores[m, pool[assigned[pool]]])[-2]
                                ]
                                for pool in pools
                            )
                        ).sum()
                    ),
                    top_three="|".join(neg.index[rr[:3]]),
                )
            )
pd.DataFrame(gaps).to_csv(w / "control_distributions.csv", index=False)


contrasts = pd.read_csv(
    w / "base_contrasts.csv", float_precision="round_trip", index_col="student_id"
)
diff = contrasts[["delta_Q", "delta_I", "delta_L"]]


def check_disjoint_fit() -> None:
    select = np.zeros(len(neg), dtype=bool)
    fit_rng = np.random.default_rng(27767)
    for ix, quota in cells:
        target = {296: 97, 99: 32, 98: 33}[quota]
        chosen = fit_rng.choice(ix[assigned[ix]], size=target, replace=False)
        select[chosen] = True
    assert select.sum() == 485 and not select[~assigned].any()
    split = pd.DataFrame(
        {
            "student_id": neg.index,
            "history": neg.history.values,
            "stratum": neg.stratum.values,
            "role": np.where(select, "fit", np.where(assigned, "calibration", "test")),
        }
    )
    split.to_csv(w / "separate_fit_ids.csv", index=False)
    fit = diff.loc[neg.index[select]]
    alt = z.copy()
    alt["Two-sided"] = ((diff - fit.mean()) / fit.std(ddof=1)).abs().max(axis=1)
    cal = alt.loc[neg.index[assigned & ~select]]
    results = []
    for name in alt:
        cutoffs = []
        for _, h in cal.groupby(neg.history):
            assert len(h) == 199
            cutoffs.append(h[name].nlargest(2).iloc[-1])
        limit = max(cutoffs)
        tp = int(alt.loc[pos.index, name].gt(limit).sum())
        fp = int(alt.loc[neg.index[~assigned], name].gt(limit).sum())
        results.append(dict(method=name, fit_n=485, cal_n=995, threshold=limit, tp=tp, fp=fp))
    pd.DataFrame(results).to_csv(w / "separate_fit.csv", index=False)


check_disjoint_fit()
neg_diff = diff.loc[neg.index].to_numpy()
pos_diff = diff.loc[pos.index].to_numpy()
rows = []
for start in range(0, N, 200):
    size = min(200, N - start)
    a = np.zeros((size, len(neg)), dtype=bool)
    for ix, take in cells:
        sub = np.argpartition(rng.random((size, len(ix))), take - 1, axis=1)[:, :take]
        a[np.arange(size)[:, None], ix[sub]] = True
    if start == 0:
        a = np.vstack([assigned, a])
    for m, name in enumerate(z):
        if name == "Two-sided":
            centers = (a @ neg_diff) / 1480
            sd = np.sqrt((a @ (neg_diff**2) - 1480 * centers**2) / 1479)

            def transform(arr: np.ndarray) -> np.ndarray:
                result = np.zeros((len(a), len(arr)))
                for c in range(3):
                    val = np.abs((arr[:, c] - centers[:, c, None]) / sd[:, c, None])
                    np.maximum(result, val, out=result)
                return result

            vals = transform(neg_diff)
            exposed = transform(pos_diff)
        else:
            vals = np.broadcast_to(scores[m], a.shape)
            exposed = positive[m]
        parts = []
        for ix in pools:
            temp = np.where(a[:, ix], vals[:, ix], -np.inf)
            parts.append(np.partition(temp, -2, axis=1)[:, -2])
        cut = np.max(parts, axis=0)
        tp = (exposed > cut[:, None]).sum(axis=1)
        hits = (vals > cut[:, None]) & ~a
        fp = np.column_stack([hits[:, ix].sum(axis=1) for ix in pools])
        if start == 0:
            rec = original.loc[name]
            assert np.isclose(cut[0], rec.cutoff, rtol=0, atol=1e-9)
            assert (tp[0], fp[0].sum()) == (rec.tp, rec.fp)
        for j in (0, len(a) - 1):
            direct = max(np.sort(vals[j, ix[a[j, ix]]])[-2] for ix in pools)
            assert cut[j] == direct and (vals[j, ~a[j]] > direct).sum() == fp[j].sum()
        rows.append(
            pd.DataFrame(
                dict(
                    method=name,
                    draw=np.arange(start + size - len(a) + 1, start + size + 1),
                    cutoff=cut,
                    tp=tp,
                    fp=fp.sum(axis=1),
                    **{h: fp[:, k] for k, h in enumerate(groups)}
                )
            )
        )
table = pd.concat(rows, ignore_index=True)
assert len(table) == (N + 1) * len(z.columns) and not table.duplicated(["method", "draw"]).any()
table.to_parquet(w / "split_draws.parquet", index=False)
out = []
for method, r in table.groupby("method", sort=False):
    sel = r[r.draw > 0]
    row = dict(method=method, draws=len(sel))
    for k in ["cutoff", "tp", "fp"] + groups:
        row[k + "_original"] = r.iloc[0][k]
        row[k + "_mean"] = sel[k].mean()
        for p, v in zip(
            ["min", "lo", "median", "hi", "max"], np.percentile(sel[k], [0, 2.5, 50, 97.5, 100])
        ):
            row[k + "_" + p] = v
    row["zero_fp_draws"] = int(sel.fp.eq(0).sum())
    out.append(row)
pd.DataFrame(out).to_csv(w / "split_summary.csv", index=False)
print("Split sensitivity complete", flush=True)
