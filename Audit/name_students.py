"""Recompute all forced choices, selective decisions and fit parameters."""

from pathlib import Path
import pandas as pd
import numpy as np

base_dir = Path(__file__).resolve().parent
import os

d = base_dir / "results"
w = Path(os.environ.get("CML_OUT", str(base_dir / "rebuilt")))
w.mkdir(parents=True, exist_ok=True)
o = w


def export(name: str, df: pd.DataFrame) -> None:
    df.to_csv(o / name, index=False, encoding="utf-8-sig", float_format="%.11g")


s = pd.read_csv(d / "students.csv")
m = pd.read_parquet(d / "decisions.parquet", filters=[("panel", "==", "mtcr")])
mt = (
    pd.read_csv(w / "student_derived.csv", low_memory=False)
    .query('panel=="mtcr"')
    .reset_index(drop=True)
)
pf = pd.read_csv(d / "profiles.csv")
names = list("QIL") + [
    "meta-llama/Llama-3.1-8B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
]
labels = list("QIL") + ["Unrelated", "Public3B", "Public1.5B"]
neg = ["Human", "Self", "Reward", "Outside", "Public"]
fit = mt.split.eq("fit").to_numpy()
test = mt.split.eq("test").to_numpy()
groups = {h: np.flatnonzero(mt.split.eq("calibration") & mt.history.eq(h)) for h in neg + labels}
assert all(len(v) == 399 for v in groups.values())
assert len(mt) == 4789 and fit.sum() == 100 and test.sum() == 300
idx = pd.Index(mt.student_id)
assert idx.is_unique and len(pf) == 558 and (pf.fit_n == 100).all()


def pr(mat: np.ndarray, ii: np.ndarray, exc: str, groupnames: list[str]) -> np.ndarray:
    return np.max(
        [
            (400 - np.searchsorted(np.sort(mat[groups[g]]), ii, side="left")) / 400
            for g in groupnames
            if g != exc
        ],
        0,
    )


decision = []
candidate = []
profile = []
for unit in ["token", "path", "character"]:
    arr = np.load(w / (unit + "_six.npy"))
    assert arr.shape == (len(mt), 16, 6) and np.isfinite(arr).all()
    raw = arr.mean(1)
    if unit == "token":
        assert np.allclose(raw[:, :3], mt[["r_Q", "r_I", "r_L"]].values)
    for k in [0, 1, 2, 4, 8, 16]:
        if k:
            av = arr.reshape(-1, k, 16 // k, 6).mean(2)
            mu = av[fit].mean(0)
            sd = av[fit].std(0, ddof=1)
            assert (sd > 0).all()
            z = ((av - mu) / sd).mean(1)
            p = (
                pf[(pf.unit == unit) & (pf.blocks == k)]
                .set_index(["block_id", "scorer_id"])
                .loc[pd.MultiIndex.from_product([range(1, k + 1), names])]
                .reset_index()
            )
            p["derived_mean"] = mu.ravel()
            p["derived_sd"] = sd.ravel()
            p["different"] = (p.fit_mean - p.derived_mean).abs().gt(1e-6) | (
                p.fit_sd - p.derived_sd
            ).abs().gt(1e-6)
            profile.append(p)
        else:
            z = raw.copy()
        for (variant, cl), g in m[(m.unit == unit) & (m.blocks == k)].groupby(
            ["variant", "candidate_list"]
        ):
            keys = cl.split(",")
            ci = [names.index(v) for v in keys]
            h = g.drop_duplicates("student_id").set_index("student_id")
            ii = idx.get_indexer(h.index)
            assert np.all(ii >= 0) and test[ii].all()
            assert len(g) == len(ii) * len(ci)
            assert all(
                g.groupby("student_id")[col].nunique(dropna=False).eq(1).all()
                for col in [
                    "D",
                    "leader",
                    "set_cutoff",
                    "name",
                    "p_set",
                    "flag",
                    "abstain",
                    "name_cutoff",
                ]
            )
            src = mt.history.to_numpy()[ii]
            gcal = ci if len(ci) >= 3 else [0, 1, 2]
            pool = raw[:, gcal].max(1)
            a = raw[ii][:, ci]
            b = z[ii][:, ci]
            dv = a.max(1)
            pset = pr(pool, dv, "", neg)
            th = max(np.sort(pool[groups[ng]])[-4] for ng in neg)
            assert np.array_equal(pset <= 0.01, dv > th)
            lead = np.array(keys)[b.argmax(1)]
            unique = (b == b.max(1, keepdims=True)).sum(axis=1) == 1
            pc = np.column_stack([pr(z[:, l], z[ii, l], labels[l], neg + labels) for l in ci])
            tc = 0.01 / len(ci)
            single = (pc <= tc).sum(axis=1) == 1
            ok = (pset <= 0.01) & unique & single & (pc[np.arange(len(ii)), b.argmax(1)] <= tc)
            hh = h[
                [
                    "unit",
                    "blocks",
                    "variant",
                    "candidate_list",
                    "D",
                    "set_cutoff",
                    "p_set",
                    "flag",
                    "leader",
                    "name_cutoff",
                    "name",
                    "abstain",
                ]
            ].copy()
            hh["source"] = src
            hh["derived_D"] = dv
            hh["derived_cut"] = th
            hh["derived_p_set"] = pset
            hh["derived_flag"] = pset <= 0.01
            hh["derived_leader"] = lead
            hh["derived_name"] = np.where(ok, lead, "NA")
            hh["derived_abstain"] = ~ok
            hh["changed_flag"] = hh.flag != hh.derived_flag
            hh["changed_leader"] = hh.leader != lead
            hh["changed_name"] = (hh.name != hh.derived_name) | (hh.abstain != hh.derived_abstain)
            hh["wrong_named"] = ok & (lead != src)
            hh["named"] = ok
            hh["forced_correct"] = lead == src
            for l, q in [
                ("D", "derived_D"),
                ("set_cutoff", "derived_cut"),
                ("p_set", "derived_p_set"),
            ]:
                hh["changed_" + l] = (hh[l] - hh[q]).abs() > 1e-6
            hh["changed_name_cut"] = abs(hh.name_cutoff - tc) > 1e-6
            decision.append(hh.reset_index())
            xx = (
                g.set_index(["student_id", "scorer_id"])
                .loc[pd.MultiIndex.from_product([h.index, keys])]
                .reset_index()[
                    ["unit", "blocks", "variant", "student_id", "scorer_id", "r_c", "z_c", "p_c"]
                ]
            )
            xx["r_calc"] = a.ravel()
            xx["z_calc"] = b.ravel()
            xx["p_all"] = pc.ravel()
            for u, v in [("r_c", "r_calc"), ("z_c", "z_calc"), ("p_c", "p_all")]:
                xx["changed_" + v] = (xx[u] - xx[v]).abs() > 1e-6
            candidate.append(xx)
xx = pd.concat(candidate, ignore_index=True)
hh = pd.concat(decision, ignore_index=True)
pp = pd.concat(profile, ignore_index=True)
assert len(xx) == len(m) == 20800 and len(hh) == 6800 and len(pp) == 558
for a in [xx, hh]:
    print(a.filter(regex="^changed").sum().to_dict())
    print(a.groupby("variant")[list(a.filter(regex="^changed"))].sum().to_string())
print(
    "profile mismatch",
    pp.different.sum(),
    (pp.derived_mean - pp.fit_mean).abs().max(),
    (pp.derived_sd - pp.fit_sd).abs().max(),
)
export("mtcr_candidates.csv", xx)
export("mtcr_assignments.csv", hh)
export("mtcr_profiles.csv", pp)
dd = hh[(hh.unit == "token") & (hh.blocks == 16)]
aa = (
    dd.groupby("variant")
    .agg(
        eligible=("student_id", "size"),
        leader_correct=("forced_correct", "sum"),
        passed=("derived_flag", "sum"),
        named=("named", "sum"),
        wrong=("wrong_named", "sum"),
        abstain=("derived_abstain", "sum"),
        changed_leader=("changed_leader", "sum"),
        changed_name=("changed_name", "sum"),
    )
    .reset_index()
)
print(aa.to_string(index=False))
export("mtcr_rosters.csv", aa)
vv = []
for unit, g in hh[hh.variant == "Full"].groupby("unit"):
    e = g[g.source != "I"].pivot(index="student_id", columns="blocks", values="forced_correct")
    for k, h in g.groupby("blocks"):
        r = dict(
            unit=unit,
            blocks=k,
            n=len(h),
            **h.groupby("source").forced_correct.sum().to_dict(),
            QL=e[k].sum(),
            corrected_vs_one=(e[k] & ~e[1]).sum(),
            lost_vs_one=(~e[k] & e[1]).sum(),
            passed=h.derived_flag.sum(),
            named=h.named.sum(),
            wrong=h.wrong_named.sum()
        )
        vv.append(r)
export("mtcr_views.csv", pd.DataFrame(vv))
assert pp.different.sum() == 0
assert not any(x.filter(regex="^changed").any().any() for x in (xx, hh))
