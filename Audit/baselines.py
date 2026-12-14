"""Rebuild the output-query methods and the base-relative comparisons."""

from pathlib import Path
import numpy as np
import pandas as pd

base_dir = Path(__file__).resolve().parent
import os

d = base_dir / "results"
w = Path(os.environ.get("CML_OUT", str(base_dir / "rebuilt")))
w.mkdir(parents=True, exist_ok=True)
o = w
s = pd.read_csv(d / "students.csv")
s = s.query("panel=='gsm' and history not in ['Reference','Answer']").set_index("student_id")
s["positive"] = s.history.isin(list("QIL"))
assert len(s) == 4780 and s.index.is_unique


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(d / "baselines.parquet", filters=[("method", "=", name)])


def export(n: str, f: pd.DataFrame) -> None:
    f.to_csv(o / n, index=False, encoding="utf-8-sig", float_format="%.17g")


full = []
panel = {}
allrows = []


def compare(method: str, values: pd.Series, variant: str = "main") -> None:
    z = s[["history", "positive", "split"]].copy()
    z["method"] = method
    z["variant"] = variant
    z["computed"] = values
    if variant == "main":
        panel[method] = z["computed"].copy()
    assert z.computed.notna().all()
    ca = z.query("split=='calibration'")
    th = ca.groupby("history").computed.apply(lambda v: v.nlargest(2).iloc[-1]).max()
    v = z[z.split.eq("test")].copy()
    n = len(v)
    ranks = []
    for _, grp in ca.groupby("history"):
        sorted_scores = np.sort(grp.computed)
        ranks.append(
            (len(grp) + 1 - np.searchsorted(sorted_scores, v.computed, side="left"))
            / (len(grp) + 1)
        )
    v["computed_rank"] = np.max(ranks, axis=0)
    v["computed_cutoff"] = th
    v["computed_flag"] = v.computed.gt(th)
    assert (v.computed_flag == (v.computed_rank <= 0.01)).all()
    p = v.positive.sum()
    point = dict(
        method=method,
        variant=variant,
        n_cal=len(ca),
        n_test=n,
        computed_cutoff=th,
        computed_tp=int((v.positive & v.computed_flag).sum()),
        computed_fp=int((~v.positive & v.computed_flag).sum()),
        auroc=(v.computed.rank()[v.positive].sum() - p * (p + 1) / 2) / p / (n - p),
    )
    if variant == "main":
        assert len(v) == 3300 and len(ca) == 1480
        full.append(v.reset_index())
    print(method, variant, th, point["computed_tp"], point["computed_fp"], flush=True)
    allrows.append(point)


mpt = load("MPT")
assert not mpt.duplicated(["model_id", "question_id"]).any()
mpt["token"] = pd.factorize(mpt.observation)[0]
codes = mpt.pivot(index="model_id", columns="question_id", values="token")
assert codes.shape[1] == 200 and not codes.isna().any().any()
assert set(codes.columns) == {f"gsm8k-{n}" for n in range(200)}
stud = codes.loc[s.index].to_numpy(dtype=np.int16)
teachers = codes.loc[list("QIL")].to_numpy(dtype=np.int16)
controls = codes.loc[["comp_" + str(i) for i in range(20)]].to_numpy(dtype=np.int16)
matches = np.column_stack([(stud == row).sum(axis=1) for row in teachers]).max(axis=1)
other = np.column_stack([(stud == row).sum(axis=1) for row in controls])
groups = pd.read_csv(base_dir / "comparator_panel.csv").group
for name, family in [
    ("main", ""),
    ("no_OPT", "facebook/opt"),
    ("no_Pythia", "EleutherAI/pythia"),
    ("no_BLOOM", "bigscience/bloom"),
]:
    score = (matches - other[:, groups.ne(family).values].max(axis=1)) / 200
    compare("MPT", pd.Series(score, index=s.index), name)
print(
    "MPT candidate records", mpt[mpt.model_id.isin(list("QIL"))].observation.unique().tolist()[:22]
)
del mpt, codes, stud, teachers, controls, other
phy = load("PhyloLM")
phy = phy.loc[phy.model_id.isin(list("QIL") + list(s.index))]
assert set(phy.question_id) == {"gsm8k-" + str(i) for i in range(9, 190, 20)}
print("prefix counts", len(phy), "n obs", phy.observation.unique().tolist()[:20])
assert np.allclose(phy.groupby(["model_id", "question_id"]).score.sum(), 1)
assert np.allclose(phy.score * 20, np.round(phy.score * 20))
freq = phy.pivot_table(
    index="model_id",
    columns=["question_id", "observation"],
    values="score",
    aggfunc="sum",
    fill_value=0,
)
assert len(freq) == 4783
normed = freq.to_numpy() / np.linalg.norm(freq.to_numpy(), axis=1)[:, None]
dots = normed[freq.index.get_indexer(s.index)] @ normed[freq.index.get_indexer(list("QIL"))].T
compare("PhyloLM", pd.Series(dots.max(axis=1), index=s.index))
bases = pd.read_csv(
    w / "base_contrasts.csv", float_precision="round_trip", index_col="student_id"
).loc[s.index]
delta = bases[["delta_Q", "delta_I", "delta_L"]]
controls = delta.loc[s.split.eq("calibration")]
assert len(controls) == 1480 and s.loc[controls.index, "positive"].sum() == 0
mu = controls.mean()
sd = controls.std(ddof=1)
pd.DataFrame(dict(mean=mu, sd=sd)).rename_axis("contrast").to_csv(w / "two_sided_fit.csv")
compare("Two-sided", ((delta - mu) / sd).abs().max(axis=1))
compare("Surplus", delta.max(axis=1))
compare("Log-PPL shift", bases.log_shift)
compare("Log-PPL shift", bases.ppl_shift, "raw_perplexity")
export("method_checks.csv", pd.DataFrame(allrows))
export("method_scores.csv", pd.concat(full))
pd.DataFrame(panel).reset_index().to_csv(o / "comparison_inputs.csv", index=False)
