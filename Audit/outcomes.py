"""Generate the student, decoding, matched-history, and training comparisons."""

import os
from pathlib import Path
from math import comb, log10
from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import beta, rankdata, binomtest

root = Path(__file__).resolve().parent
w = Path(os.environ.get("CML_OUT", str(root / "rebuilt")))
d = root / "results"
rng = np.random.default_rng(27765)
B = 20000
teachers = list("QIL")
controls = ["Human", "Self", "Reward", "Outside", "Public"]


def interval(k: int, n: int) -> tuple[float, float]:
    a = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    b = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return a, b


def pct(x: np.ndarray) -> tuple[float, float]:
    return tuple(np.percentile(x, [2.5, 97.5]))


def auc(values: np.ndarray, pos: np.ndarray) -> float:
    a = int(pos.sum())
    return float((rankdata(values)[pos].sum() - a * (a + 1) / 2) / (a * (len(values) - a)))


def paired(values: np.ndarray, history: np.ndarray) -> np.ndarray:
    result = np.zeros(B)
    for h in sorted(set(history)):
        rows = values[history == h]
        v, c = np.unique(rows, return_counts=True)
        result += rng.multinomial(len(rows), c / len(rows), size=B) @ v
    return result / len(values)


def write(name: str, tab: pd.DataFrame | list) -> None:
    pd.DataFrame(tab).to_csv(
        w / (name + ".csv"), index=False, encoding="utf8", float_format="%.12g", na_rep="NA"
    )


def rank_groups(cal: pd.DataFrame, key: str, values: np.ndarray) -> np.ndarray:
    return np.max(
        [
            (len(g) + 1 - np.searchsorted(np.sort(g[key]), values, side="left")) / (len(g) + 1)
            for _, g in cal.groupby("history")
        ],
        0,
    )


def cut(cal: pd.DataFrame, key: str = "D") -> float:
    return max(np.sort(g[key])[-2] for _, g in cal.groupby("history"))


x = pd.read_csv(w / "student_derived.csv", low_memory=False, float_precision="round_trip")
decisions = []


def add_decisions(
    ids: pd.Series,
    values: np.ndarray,
    prob: np.ndarray,
    threshold: float,
    method: str = "CML",
    panel: str = "gsm",
    decoder: str = "T0.6",
    reference: str = "verified",
    setting: str = "recalibrated",
) -> None:
    assert np.array_equal(values > threshold, prob <= 0.01)
    decisions.append(
        pd.DataFrame(
            dict(
                panel=panel,
                student_id=ids.to_numpy(),
                method=method,
                decoder=decoder,
                reference_condition=reference,
                variant=setting,
                D=values,
                set_cutoff=threshold,
                p_set=prob,
                flag=(values > threshold).astype(int),
            )
        )
    )


g = x.query('panel=="gsm" and reference_condition=="verified"').reset_index(drop=True)
r = np.load(w / "responses.npy")
assert len(r) == len(g) and r.shape[1] == 200
g["raw_max"] = g[["raw_Q", "raw_I", "raw_L"]].max(axis=1)
g["count_gt0"] = (r > 0).sum(1)
cal = g.query('decoder=="T0.6" and split=="calibration"')
assert len(cal) == 5 * 296
hold = g.query('decoder=="T0.6" and split=="test"')
test = hold[hold.history != "Answer"]
tid = test.student_id
y = test.history.isin(teachers).to_numpy()
cutoff = cut(cal)
ref_hit = test.D.to_numpy() > cutoff
metrics = []
for name in [*controls, *teachers, "Answer"]:
    t = hold[hold.history == name]
    a = cal[cal.history == name]
    hit = int((t.D > cutoff).sum())
    zero = int((t.D > 0).sum())
    lo, hi = interval(hit, len(t))
    zl, zu = interval(zero, len(t))
    row = dict(
        history=name,
        calibration=len(a),
        cal_flag=int((a.D > cutoff).sum()) if len(a) else np.nan,
        n=len(t),
        responses=int(t.n.sum()),
        positive_responses=t.count_gt0.sum(),
        zero=zero,
        zero_lo=zl,
        zero_hi=zu,
        threshold=cutoff,
        flagged=hit,
        lower=lo,
        upper=hi,
    )
    for key in [
        "base_tokens",
        "correct",
        "steps",
        "step_label",
        "H_R",
        "H_S",
        "E",
        "r_Q",
        "r_I",
        "r_L",
        "D",
    ]:
        row[key] = t[key].mean()
        row[key + "_sd"] = t[key].std(ddof=1)
    metrics.append(row)
write("history", metrics)
matches = []
for src, layer in [("I", "short_I"), ("Q", "long_Q"), ("L", "long_L")]:
    e = test[test.history == src]
    for h in controls[1:]:
        z = test[(test.history == h) & (test.stratum == layer)]
        assert (len(e), len(z)) == (100, 200)
        row = dict(
            source=src,
            control=h,
            layer=layer,
            exposed=len(e),
            unexposed=len(z),
            false_flags=int((z.D > cutoff).sum()),
        )
        for col in [
            "base_tokens",
            "correct",
            "steps",
            "step_label",
            "H_S",
            "H_R",
            "D",
            "E",
            "A_" + src,
            "K_" + src,
        ]:
            label = col[0] if col[:2] in {"A_", "K_"} else col
            row["exposed_" + label] = e[col].mean()
            row["control_" + label] = z[col].mean()
            row["delta_" + label] = e[col].mean() - z[col].mean()
        assert abs(row["delta_E"] + row["delta_K"] - row["delta_A"]) < 1e-9
        matches.append(row)
write("matched_controls", matches)
meth = pd.read_csv(w / "method_scores.csv", float_precision="round_trip")
comparisons = []
for method in [
    "CML",
    "Raw maximum",
    "Length",
    "MPT",
    "PhyloLM",
    "Two-sided",
    "Surplus",
    "Log-PPL shift",
]:
    col = {"CML": "D", "Length": "base_tokens", "Raw maximum": "raw_max"}.get(method)
    if col:
        values = test[col].to_numpy()
        th = cut(cal, col)
        prob = rank_groups(cal, col, values)
    else:
        z = meth[meth.method == method].set_index("student_id").loc[tid]
        values = z.computed.to_numpy()
        prob = z.computed_rank.to_numpy()
        th = z.computed_cutoff.iloc[0]
    hit = values > th
    add_decisions(tid, values, prob, th, method)
    fp = int(hit[~y].sum())
    tp = int(hit[y].sum())
    fl, fh = interval(fp, int(sum(~y)))
    tl, tu = interval(tp, int(sum(y)))
    a = int(sum(ref_hit & ~hit & y))
    b = int(sum(~ref_hit & hit & y))
    dif = ref_hit[y].astype(int) - hit[y].astype(int)
    lo, hi = pct(paired(dif, test.history.to_numpy()[y]))
    comparisons.append(
        dict(
            method=method,
            cutoff=th,
            auc=auc(values, y),
            tp=tp,
            tpr=hit[y].mean(),
            tpr_lo=tl,
            tpr_hi=tu,
            fp=fp,
            fpr=hit[~y].mean(),
            fpr_lo=fl,
            fpr_hi=fh,
            cml_only=a,
            alternative_only=b,
            delta=dif.mean(),
            delta_lo=lo,
            delta_hi=hi,
            mcnemar=binomtest(a, a + b).pvalue if a + b else 1,
        )
    )
write("methods", comparisons)
assert comparisons[0]["auc"] == 1 and test.D[y].min() > test.D[~y].max()
write(
    "student_tests",
    [
        dict(
            test=key,
            n=int(sum(sel)),
            positives=int(sum(y & sel)),
            flags=int(sum((test.D.to_numpy() > threshold) & y & sel)),
            false_flags=int(sum((test.D.to_numpy() > threshold) & ~y & sel)),
            tp_lo=interval(int(sum((test.D.to_numpy() > threshold) & y & sel)), int(sum(y & sel)))[
                0
            ],
            tp_hi=interval(int(sum((test.D.to_numpy() > threshold) & y & sel)), int(sum(y & sel)))[
                1
            ],
            fp_hi=interval(
                int(sum((test.D.to_numpy() > threshold) & ~y & sel)), int(sum(~y & sel))
            )[1],
            log10_complete_separation_p=-log10(comb(int(sum(sel)), int(sum(y & sel)))),
        )
        for key, sel, threshold in [
            ("zero", np.ones(len(y), bool), 0.0),
            ("all", np.ones(len(y), bool), cutoff),
            ("nonhuman", test.history.ne("Human").to_numpy(), cutoff),
        ]
    ],
)
original = x[x.panel == "original12"].copy()
for scale, prefix in [("token", "r_"), ("path", "A_"), ("character", "char_")]:
    original[scale + "_winner"] = original[[prefix + t for t in teachers]].idxmax(axis=1).str[-1:]
write("original_students", original)
z = pd.read_csv(w / "original.csv")
z = z[z.valid]
base = z[z.decoder == "T0.6"]
co = base[base.history == "Human"]
trq = co.maximum.quantile(0.99)
orig_dec = []
for dec, raw in z.groupby("decoder"):
    sub = raw.merge(
        base[["student_id", "question_id"]], on=["student_id", "question_id"], validate="one_to_one"
    )
    assert len(sub) == 2399
    neg = sub[sub.history == "Human"]
    pos = sub[sub.history != "Human"]
    counts = (
        pos.assign(passed=(pos.maximum > trq).astype(int))
        .groupby(["history", "student_id"])
        .passed.agg(["sum", "size"])
    )
    num = np.zeros((B,))
    denom = np.zeros((B,))
    for h in teachers:
        part = counts.loc[h]
        sel = rng.multinomial(3, [1 / 3] * 3, size=B)
        num += sel @ part["sum"].values
        denom += sel @ part["size"].values
    lo, hi = pct(num / denom)
    orig_dec.append(
        dict(
            decoder=dec,
            actual_n=len(raw),
            common_n=len(sub),
            cutoff=trq,
            detected=sum(pos.maximum > trq),
            positive=len(pos),
            false_flags=sum(neg.maximum > trq),
            negative=len(neg),
            tpr_lo=lo,
            tpr_hi=hi,
        )
    )
write("original_decoding", orig_dec)
cases = []
for cond in ["verified", "int8", "prompt", "checkpoint"]:
    tags = x[(x.panel == "gsm") & (x.reference_condition == cond) & (x.decoder == "T0.6")]
    t = tags.set_index("student_id").loc[tid]
    a = tags[tags.split == "calibration"]
    for setting, ref in [("frozen", cal), ("recalibrated", a)]:
        th = cut(ref)
        hit = t.D.to_numpy() > th
        ph = rank_groups(ref, "D", t.D.to_numpy())
        if cond != "verified" or setting != "recalibrated":
            add_decisions(tid, t.D.to_numpy(), ph, th, reference=cond, setting=setting)
        assert np.array_equal(hit, ph <= 0.01)
        cases.append(
            dict(
                condition=cond,
                setting=setting,
                cutoff=th,
                detected=sum(hit & y),
                false_flags=sum(hit & ~y),
                lost=sum(ref_hit & ~hit & y),
                gained=sum(~ref_hit & hit & y),
                mean_shift=np.mean(t.D.to_numpy() - test.D.to_numpy()),
                min_positive=t.D.to_numpy()[y].min(),
                max_control=t.D.to_numpy()[~y].max(),
            )
        )
write("reference", cases)
rc = max(np.quantile(r[c.index], 0.99) for _, c in cal.groupby("history"))
cases = []
for dec in ["T0.6", "greedy", "T1.0"]:
    t = g[(g.decoder == dec) & (g.split == "test") & (g.history != "Answer")]
    h = t.history.to_numpy()
    pos = np.isin(h, teachers)
    v = r[t.index]
    hit = t.D.to_numpy() > cutoff
    if dec != "T0.6":
        add_decisions(
            t.student_id,
            t.D.to_numpy(),
            rank_groups(cal, "D", t.D.to_numpy()),
            cutoff,
            decoder=dec,
            setting="frozen",
        )
    counts = (v > rc).sum(1)
    assert v[pos].min() > v[~pos].max()
    lo, hi = pct(paired(counts[pos] / v.shape[1], h[pos]))
    cases.append(
        dict(
            decoder=dec,
            student_cut=cutoff,
            detected=sum(hit & pos),
            false_flags=sum(hit & ~pos),
            response_cut=rc,
            response_tp=counts[pos].sum(),
            response_fp=counts[~pos].sum(),
            positive=v[pos].size,
            negative=v[~pos].size,
            tpr_lo=lo,
            tpr_hi=hi,
            response_auc=1.0,
            auc_lo=1.0,
            auc_hi=1.0,
        )
    )
write("expanded_decoding", cases)
f = x[x.panel == "objective"].copy()
f["passed"] = f.D > cutoff
f["n_correct"] = (f.n * f.correct).round().astype(int)
for decoder, sub in f.groupby("decoder"):
    v = sub.D.to_numpy()
    add_decisions(
        sub.student_id,
        v,
        rank_groups(cal, "D", v),
        cutoff,
        panel="objective",
        decoder=decoder,
        setting="frozen",
    )
all_dec = pd.concat(decisions, ignore_index=True)
assert len(all_dec) == 3300 * 17 + 5400
assert not all_dec.duplicated(
    ["panel", "student_id", "decoder", "reference_condition", "method", "variant"]
).any()
all_dec.to_csv(w / "recalculated_decisions.csv", index=False)
cols = ["pair_id", "history", "train_seed", "decoder", "update"]
f = f.merge(
    f[f["lambda"] == 0][cols + ["passed", "correct"]],
    on=cols,
    suffixes=["", "_0"],
    validate="many_to_one",
)
assert len(f) == 5400
pairs = []
for (reg, lam, dec), z in f.groupby(["update", "lambda", "decoder"]):
    assert len(z) == 300
    diff = z.passed.astype(int) - z.passed_0.astype(int)
    acc = z.correct - z.correct_0
    ci = pct(paired(diff.to_numpy(), z.history.to_numpy()))
    ai = pct(paired(acc.to_numpy(), z.history.to_numpy()))
    pairs.append(
        dict(
            update=reg,
            weight=lam,
            decoder=dec,
            detected=z.passed.sum(),
            mean_D=z.D.mean(),
            min_D=z.D.min(),
            lost=(diff < 0).sum(),
            gained=(diff > 0).sum(),
            correct=z.n_correct.sum(),
            questions=z.n.sum(),
            accuracy=z.correct.mean(),
            delta=diff.mean(),
            delta_lo=ci[0],
            delta_hi=ci[1],
            accuracy_delta=acc.mean(),
            accuracy_delta_lo=ai[0],
            accuracy_delta_hi=ai[1],
        )
    )
write("paired_objective", pairs)
mt = pd.read_csv(w / "mtcr_assignments.csv", keep_default_na=False)
assert not mt.filter(regex="^changed").any().any()
write(
    "mtcr_by_source",
    mt.query('unit=="token" and blocks==16')
    .groupby(["variant", "source"])
    .agg(
        n=("student_id", "size"),
        passed=("flag", "sum"),
        named=("named", "sum"),
        wrong=("wrong_named", "sum"),
        abstained=("abstain", "sum"),
    )
    .reset_index(),
)
print("8 methods, 4 references, 3 decoders, 18 update conditions and 6 rosters checked.")
