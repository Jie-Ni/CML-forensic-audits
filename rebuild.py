"""Rebuild the response-level and student-level comparisons from data.zip."""

import argparse
import itertools
from math import comb
from pathlib import Path

import expanded_analysis as expanded
import multiview_analysis as multiview
import numpy as np
import pandas as pd
from scipy.stats import beta, mannwhitneyu

BASE = Path(__file__).resolve().parent
R = "results"
T = list("QIL")
U = T + ["S"]
sources = T + ["H"]


def auc(x: np.ndarray, y: np.ndarray) -> float:
    y = np.sort(np.asarray(y))
    return float(
        (np.searchsorted(y, x, "left") + np.searchsorted(y, x, "right")).mean() / (2 * len(y))
    )


def cp(k: int, n: int) -> tuple[float, float]:
    return (
        float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0,
        float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0,
    )


def val(v: pd.DataFrame, z: str) -> np.ndarray:
    return v[[z + c for c in T]].to_numpy()


def load() -> pd.DataFrame:
    t = expanded.responses(R)
    s = expanded.scores(R)
    st = expanded.roster(R)
    p = expanded.pairs(t.trace_id)
    assert len(t) == 16800 and len(s) == 68600 and set(t.trace_id) == set(s.trace_id)
    assert st.training_instance_id.is_unique
    t = t.merge(
        st[["panel", "student_id", "history", "train_seed"]],
        on=["panel", "student_id"],
        validate="m:1",
    )
    t["src"] = t.history.replace({"Human": "H", "Reference": "B"})
    t["run"] = t.student_id.str.extract(r"_s(\d+)$")[0].fillna("0").astype(int)
    t.loc[t.src == "B", "run"] = t.loc[t.src == "B", "draw_id"].astype(int)
    t["j"] = t.question_id.str.split("-").str[-1].astype(int)
    s["per"] = s.sum_lp / s.n_tokens
    for f, prefix in [("per", "t"), ("n_tokens", "n"), ("sum_lp", "p")]:
        t = t.join(
            s.pivot(index="trace_id", columns="scorer_id", values=f).add_prefix(prefix),
            on="trace_id",
        )
    for c in U:
        t["k" + c] = t["p" + c] / t.unicode_chars
    assert (t.groupby(["panel", "student_id", "decoder", "draw_id"]).j.nunique() == 200).all()
    assert t[[f"t{c}" for c in T]].notna().all().all()
    assert t[t.panel != "E_ref"].tS.notna().all()
    pairs = t[t.src != "B"][["panel", "question_id", "trace_id"]].merge(
        t[(t.src == "B") & (t.panel != "E_ref")][["panel", "question_id", "trace_id"]],
        on=["panel", "question_id"],
    )
    assert len(p) == len(pairs) == 29600 and set(
        zip(p.student_trace_id, p.reference_trace_id)
    ) == set(zip(pairs.trace_id_x, pairs.trace_id_y))
    return t.sort_values(["panel", "src", "run", "decoder", "j"]).reset_index(drop=True)


def contrast(a: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    a = a.copy()
    cols = ["self_nll_sum"] + [z + c for z in "tpk" for c in U]
    b = ref.groupby("question_id")[cols].mean().loc[a.question_id].reset_index(drop=True)
    a = a.reset_index(drop=True)
    for c in U:
        for x, y in [("t", "r"), ("p", "A"), ("k", "C")]:
            a[y + c] = a[x + c] - b[x + c]
        a["u" + c] = a["t" + c] - a.tS
    a["HR"] = b.self_nll_sum
    a["HS"] = a.self_nll_sum
    a["E"] = a.HR - a.HS
    a["BR"] = -b.tS
    a["BS"] = -a.tS
    for c in T:
        a["K" + c] = a["A" + c] - a.E
        a["B" + c] = a["r" + c] - a.rS
    a["CML"] = val(a, "r").max(axis=1)
    a["surplus"] = val(a, "u").max(axis=1)
    a["raw"] = val(a, "t").max(axis=1)
    a["absolute"] = np.abs(val(a, "u")).max(axis=1)
    a["reversed"] = -a.surplus
    a["length"] = a.nS
    return a


def aggregate(a: pd.DataFrame) -> pd.DataFrame:
    cols = ["panel", "decoder", "src", "student_id", "run", "train_seed"]
    h = (
        a.groupby(cols, sort=False)[
            [
                "correct",
                "steps",
                "step_label",
                "unicode_chars",
                "CML",
                "surplus",
                "length",
                "BR",
                "BS",
                "HR",
                "HS",
                "E",
                "rS",
            ]
            + [z + c for z in "rACKBt" for c in T]
        ]
        .mean()
        .reset_index()
    )
    for z in "rACKt":
        h["top_" + z] = np.array(T)[val(h, z).argmax(axis=1)]
        h["max_" + z] = val(h, z).max(axis=1)
    h["D"] = h.max_r
    return h


def ranked(a: pd.DataFrame, metric: str, xs: list, neg: pd.DataFrame) -> dict:
    pos = a[a.src.isin(xs)]
    x = pos[metric].to_numpy()
    y = neg[metric].to_numpy()
    cut = np.quantile(y, 0.99)
    return dict(
        npos=len(x),
        nneg=len(y),
        auc=auc(x, y),
        q99=cut,
        tp=int((x > cut).sum()),
        fp=int((y > cut).sum()),
        tp0=int((x > 0).sum()),
        fp0=int((y > 0).sum()),
    )


def math_ranges(a: pd.DataFrame, metric: str) -> dict:
    def grouped(src: str) -> np.ndarray:
        data = a.loc[a.src == src].pivot(index="student_id", columns="question_id", values=metric)
        assert data.shape == (10, 200) and data.notna().all().all()
        return data.to_numpy()

    rng = np.random.default_rng(27765)
    draws = rng.integers(10, size=(10000, 4, 10))
    y = grouped("H")
    cut = np.concatenate(
        [np.quantile(y[ix], 0.99, axis=(1, 2)) for ix in np.split(draws[:, 3], 40)]
    )
    out = {}
    for j, src in enumerate(T):
        x = grouped(src)
        areas = np.array([[auc(u, v) for v in y] for u in x])
        paired = areas[draws[:, j, :, None], draws[:, 3, None, :]].mean(axis=(1, 2))
        above = np.stack([1 - np.searchsorted(np.sort(u), cut, "right") / len(u) for u in x])
        tpr = np.take_along_axis(above.T, draws[:, j], axis=1).mean(axis=1)
        out[src] = np.stack([paired, tpr])
    return out


def samples(a: pd.DataFrame, metric: str, xs: list) -> tuple:
    def pack(src: str) -> np.ndarray:
        return np.stack([x[metric].to_numpy() for _, x in a[a.src == src].groupby("run")])

    xx = np.concatenate([pack(src) for src in xs])
    yy = pack("H")
    assert xx.shape == (len(xs) * 3, 200) and yy.shape == (3, 200)
    area = np.array([[auc(i, j) for j in yy] for i in xx])
    combos = np.array(list(itertools.product(range(3), repeat=3)))
    weights, counts = np.unique(
        np.eye(3, dtype=int)[combos].sum(axis=1), axis=0, return_counts=True
    )
    inds = np.array(list(itertools.product(range(len(weights)), repeat=len(xs) + 1)))
    ww = weights[inds]
    freq = counts[inds].prod(axis=1)
    wp = ww[:, :-1].reshape(len(ww), -1)
    wn = ww[:, -1]
    area_draws = ((wp @ area) * wn).sum(axis=1) / (9 * len(xs))
    cuts = np.array([np.quantile(np.repeat(yy, w, axis=0), 0.99) for w in weights])
    tails = np.array([(xx > cut).mean(axis=1) for cut in cuts])
    tpr_draws = (wp * tails[inds[:, -1]]).sum(axis=1) / (3 * len(xs))
    assert freq.sum() == 27 ** (1 + len(xs))
    return area_draws, tpr_draws, freq


def interval(a: np.ndarray, f: np.ndarray) -> np.ndarray:
    return np.quantile(np.repeat(a, f), [0.025, 0.975])


def rotation(a: pd.DataFrame, sc: str, ys: list) -> dict:
    scores = val(a, "r")[:, [T.index(y) for y in ys]].max(axis=1)
    rows = []
    for k in range(3):
        train = (a.src == "H") & (a.run != k)
        test = (a.src == "H") & (a.run == k)
        exposed = (a.src == sc) & (a.run == k)
        z = np.quantile(scores[train], 0.99)
        rows.append([z, int((scores[exposed] > z).sum()), int((scores[test] > z).sum())])
    return dict(
        teachers="".join(ys),
        source=sc,
        detected=sum(z[1] for z in rows),
        false=sum(z[2] for z in rows),
        **{
            col + str(i): row[j]
            for i, row in enumerate(rows)
            for j, col in enumerate(["cut", "tp", "fp"])
        },
    )


def compare(a: pd.DataFrame, base: pd.DataFrame) -> list[dict]:
    pairs = []
    for actor in T:
        for ref, neg in [(base, a[a.src == "H"]), (a[a.src == "H"], base)]:

            def rawdiff(frm: pd.DataFrame) -> np.ndarray:
                return (
                    (
                        frm.set_index(["run", "j"])["t" + actor]
                        - ref.set_index(["run", "j"])["t" + actor]
                    )
                    .sort_index()
                    .to_numpy()
                )

            x, y = rawdiff(a[a.src == actor]), rawdiff(neg)
            b = np.array(
                [
                    auc(x.reshape(3, 200)[list(ids)].ravel(), y.reshape(3, 200)[list(ids)].ravel())
                    for ids in itertools.product(range(3), repeat=3)
                ]
            )
            lo, hi = np.quantile(b, [0.025, 0.975])
            pairs.append(
                dict(
                    scorer=actor,
                    reference=ref.src.iloc[0],
                    auc=auc(x, y),
                    fp0=int((y > 0).sum()),
                    lo=lo,
                    hi=hi,
                )
            )
    return pairs


def run(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)

    def save(key: str, rows) -> None:
        pd.DataFrame(rows).to_csv(dest / (key + ".csv"), index=False, float_format="%.17g")

    t = load()
    pool = {}
    for task in ["A_GSM8K", "A_MATH"]:
        v = t[t.panel == task]
        ref = v[v.src == "B"]
        for dec, g in v[v.src != "B"].groupby("decoder"):
            pool[(task, dec)] = contrast(g, ref)
    allr = pd.concat(list(pool.values()), ignore_index=True)
    st = aggregate(allr)
    save("student_derived", st)
    save(
        "response_scores",
        allr[
            [
                "trace_id",
                "panel",
                "src",
                "decoder",
                "student_id",
                "question_id",
                "CML",
                "surplus",
                "raw",
                "length",
                "E",
                "HR",
                "HS",
            ]
            + [x + y for x in "rACK" for y in T]
        ],
    )
    g = pool["A_GSM8K", "T0.6"]
    m = pool["A_MATH", "T0.6"]
    a = t[t.panel == "A_GSM8K"]
    b = a[a.src == "B"]
    h = aggregate(g)
    refcmp = compare(g, b)
    save("swap", refcmp)
    ranks = []
    math_draws = {}
    rot = []
    ci = []
    for task, table in [("GSM8K", g), ("MATH", m)]:
        for k, xs in [
            ("all", T),
            ("cross", ["Q", "L"]),
            ("same", ["I"]),
            ("Q", ["Q"]),
            ("L", ["L"]),
        ]:
            prior = None
            for met in ["CML", "raw", "surplus", "reversed", "absolute", "length"]:
                stat = ranked(table, met, xs, table[table.src == "H"])
                if task == "GSM8K":
                    ad, td, f = samples(table, met, xs)
                    stat["auc_lo"], stat["auc_hi"] = interval(ad, f)
                    stat["tp_lo"], stat["tp_hi"] = interval(td, f)
                    if met == "CML":
                        prior = ad
                    if met == "raw":
                        lo, hi = interval(prior - ad, f)
                        ci.append(
                            dict(
                                group=k, difference=np.average(prior - ad, weights=f), lo=lo, hi=hi
                            )
                        )
                else:
                    if met not in math_draws:
                        math_draws[met] = math_ranges(table, met)
                    ad, td = np.mean([math_draws[met][v] for v in xs], axis=0)
                    stat["auc_lo"], stat["auc_hi"] = np.quantile(ad, [0.025, 0.975])
                    stat["tp_lo"], stat["tp_hi"] = np.quantile(td, [0.025, 0.975])
                ranks.append(dict(task=task, group=k, score=met, **stat))
    save("detection", ranks)
    save("paired_areas", ci)
    for held in range(3):
        fit = g[(g.src == "H") & (g.run != held)]
        test = g[(g.src == "H") & (g.run == held)]
        z = val(fit, "u")

        def centered(t: pd.DataFrame) -> np.ndarray:
            return np.abs((val(t, "u") - z.mean(axis=0)) / z.std(axis=0, ddof=1)).max(axis=1)

        for met in ["CML", "raw", "surplus", "reversed", "absolute", "length", "two_sided"]:

            def col(t: pd.DataFrame) -> np.ndarray:
                return centered(t) if met == "two_sided" else t[met].to_numpy()

            cut = np.quantile(col(fit), 0.99)
            rot.append(
                dict(
                    held=held,
                    method=met,
                    cutoff=cut,
                    in_sample=int((col(fit) > cut).sum()),
                    false=int((col(test) > cut).sum()),
                    detected=int((col(g[(g.src != "H") & (g.run == held)]) > cut).sum()),
                    same_auc=auc(col(g[g.src == "I"]), col(test)),
                )
            )
    save("held_out", rot)
    roster = []
    decisions = []
    for kind in ["full", "sibling_absent", "source_absent", "expanded"]:
        for source in sources:
            gy = g[g.src == source].copy()
            if kind == "expanded":
                gy = gy[gy.run == 0].copy()
            active = T.copy()
            if kind == "sibling_absent" and source in ["Q", "L"]:
                active.remove("L" if source == "Q" else "Q")
            if kind == "source_absent" and source != "H":
                active.remove(source)
            scores = gy[["r" + c for c in active]].copy()
            scores.columns = active
            if kind == "expanded":
                for c in ["S", "Qwen2.5-3B-Instruct", "Qwen2.5-1.5B-Instruct"]:
                    scores[c] = gy["t" + c] - gy.question_id.map(
                        b[b.run == 0].set_index("question_id")["t" + c]
                    )
            lead = scores.idxmax(axis=1)
            emitted = scores.max(axis=1) > 0
            wrong = (lead != source) & emitted
            decisions.extend(
                dict(
                    trace_id=tr,
                    setting=kind,
                    src=source,
                    leader=winner,
                    score=val0,
                    named=flag,
                    wrong=err,
                )
                for tr, winner, val0, flag, err in zip(
                    gy.trace_id, lead, scores.max(axis=1), emitted, wrong
                )
            )
            roster.append(
                dict(
                    setting=kind,
                    src=source,
                    n=len(gy),
                    wrong=int(wrong.sum()),
                    abstain=int((~emitted).sum()),
                    correct=int((~wrong & emitted).sum()),
                )
            )
    save("roster", roster)
    save("trace_decisions", decisions)
    budget = []
    for source in ["Q", "L"]:
        x = np.stack([val(v.sort_values("j"), "r") for _, v in g[g.src == source].groupby("run")])
        for n in [10, 20, 50, 100, 200]:
            if n == 200:
                y = x.mean(axis=1)
            else:
                cs = np.pad(np.concatenate([x, x], axis=1).cumsum(axis=1), ((0, 0), (1, 0), (0, 0)))
                y = ((cs[:, n : n + 200] - cs[:, :200]) / n).reshape(-1, 3)
            budget.append(
                dict(
                    source=source,
                    n=n,
                    cases=len(y),
                    positive=int((y.max(axis=1) > 0).sum()),
                    correct=int((y.argmax(axis=1) == T.index(source)).sum()),
                )
            )
    save("budget", budget)
    rem = []
    roi = []
    for source in T:
        active = [v for v in T if v != source]
        roi.extend([rotation(g, source, T), rotation(g, source, active)])
        for _, student in h[h.src == source].iterrows():
            winner = max(active, key=lambda c: student["r" + c])
            score = student["r" + winner]
            hcut = h[h.src == "H"][["r" + c for c in active]].max().max()
            eligible = [c for c in active + ["H"] if c != winner]
            ucut = h[h.src.isin(eligible)]["r" + winner].max()
            rem.append(
                dict(
                    student=student.student_id,
                    source=source,
                    run=student.run,
                    full=student.D,
                    reduced=score,
                    winner=winner,
                    hcut=hcut,
                    ucut=ucut,
                    wrong=int(score > max(hcut, ucut)),
                )
            )
    save("source_omission", rem)
    save("omission_folds", roi)
    grid = np.array(list(itertools.product(range(3), repeat=9)))
    sums = []
    for offset in [0, 1]:
        counts = np.array([[r["tp" + str(i)] for i in range(3)] for r in roi[offset::2]])
        sums.append(sum(counts[k][grid[:, 3 * k : 3 * k + 3]].sum(axis=1) for k in range(3)) / 1800)
    save(
        "omission_intervals",
        [
            dict(setting=k, mean=x.mean(), lo=np.quantile(x, 0.025), hi=np.quantile(x, 0.975))
            for k, x in zip(["full", "absent", "difference"], [sums[0], sums[1], sums[0] - sums[1]])
        ],
    )

    refrows = []
    studrows = []
    decoded = []

    def fixed(z: pd.DataFrame) -> float:
        return np.quantile(z.loc[z.src == "H", "CML"], 0.99)

    def sensitivity(key: str, z: pd.DataFrame, cut: float) -> dict:
        pos = z.src != "H"
        agg = aggregate(z)
        exposure = agg.src != "H"
        recut = fixed(z)
        studrows.append(agg.assign(setting=key))
        return dict(
            setting=key,
            cut=cut,
            exposed=int((z.loc[pos, "CML"] > cut).sum()),
            controls=int((z.loc[~pos, "CML"] > cut).sum()),
            refit=recut,
            refit_tp=int((z.loc[pos, "CML"] > recut).sum()),
            refit_fp=int((z.loc[~pos, "CML"] > recut).sum()),
            zero=int((agg.loc[exposure, "D"] > 0).sum()),
            zero_h=int((agg.loc[~exposure, "D"] > 0).sum()),
            correct=int((agg.loc[exposure, "src"] == agg.loc[exposure, "top_r"]).sum()),
            mean=agg.D.mean(),
            auc=auc(z.loc[pos, "CML"], z.loc[~pos, "CML"]),
        )

    for dec in ["T0.6", "greedy", "T1.0"]:
        decoded.append(sensitivity(dec, pool["A_GSM8K", dec], fixed(g)))
    e = t[t.panel == "E_ref"]
    e0 = contrast(g, e[e.student_id == "ref_verified"])
    for key in ["verified", "int8", "prompt", "checkpoint"]:
        sub = e[e.student_id == "ref_" + key]
        mat = contrast(g, sub)
        out = sensitivity(key, mat, fixed(e0))
        for c0 in T:
            out["shift_" + c0] = (mat["r" + c0] - e0["r" + c0]).mean()
        refrows.append(out)
    save("decoders", decoded)
    save("reference", refrows)
    for k, br in b.groupby("run"):
        sensitivity("base_draw_" + str(k), contrast(g, br), fixed(g))
    save("alternative_students", pd.concat(studrows))
    signs = []
    for group, tag in [(T, "all"), (["Q"], "Q"), (["I"], "I"), (["L"], "L"), (["H"], "H")]:
        sub = h[h.src.isin(group)]
        for key in ["D", "CML", "max_t", "surplus"]:
            k = int((sub[key] > 0).sum())
            lo, hi = cp(k, len(sub))
            signs.append(dict(src=tag, score=key, k=k, n=len(sub), lo=lo, hi=hi))
    mh = aggregate(m)
    assert mh.train_seed.nunique() == len(mh) == 40
    for src, sub in mh.groupby("src"):
        k = int((sub.D > 0).sum())
        lo, hi = cp(k, len(sub))
        signs.append(dict(src="MATH_" + src, score="D", k=k, n=len(sub), lo=lo, hi=hi))
    save("student_signs", signs)
    perm = []
    for key in ["D", "CML"]:
        for label, items in [("all", T)] + [(x, [x]) for x in T]:
            xy = h[h.src.isin(items + ["H"])]
            order = xy[key].rank(method="average").to_numpy()
            seen = order[xy.src.eq("H")].sum()
            stats = [sum(q) for q in itertools.combinations(order, 3)]
            perm.append(
                dict(
                    method=key,
                    src=label,
                    lower=int(np.sum(np.array(stats) <= seen)),
                    total=len(stats),
                )
            )
    control = mh.loc[mh.src == "H", "D"]
    treated = mh.loc[mh.src != "H", "D"]
    assert mh.D.is_unique
    total = comb(len(mh), len(control))
    p = mannwhitneyu(control, treated, alternative="less", method="exact").pvalue
    perm.append(dict(method="D", src="MATH_all", lower=round(p * total), total=total))
    save("permutation", perm)
    extra = []
    for src0 in sources:
        sub = g[g.src == src0]
        for key in ["rQ", "rI", "rL", "CML"]:
            extra.append(
                dict(
                    src=src0,
                    score=key,
                    mean=sub[key].mean(),
                    sd=sub[key].std(),
                    positive=int((sub[key] > 0).sum()),
                    n=len(sub),
                )
            )
    save("score_distributions", extra)
    mp, _, all_ph = expanded.queries()
    ph = all_ph.loc[all_ph.model_id.isin(T)].copy()
    assert len(mp) == 4600 and len(ph) == 600
    assert (
        not mp.duplicated(["model_id", "question_id"]).any()
        and not ph.duplicated(["model_id", "question_id", "draw_id"]).any()
    )
    assert ph.groupby(["model_id", "question_id"]).size().eq(20).all()
    px = mp.pivot(index="model_id", columns="question_id", values="raw_bytes_hex")
    assert px.shape == (23, 200) and not px.isna().any().any()
    ph["event"] = [str((x, y)) for x, y in zip(ph.first_four_chars, ph.ended_early)]
    freq = (
        ph.pivot_table(
            index="model_id",
            columns=["question_id", "event"],
            aggfunc="size",
            fill_value=0,
        )
        / 20
    )
    out = []
    for a1, a2 in itertools.combinations(T, 2):
        x, y = freq.loc[a1].to_numpy(), freq.loc[a2].to_numpy()
        out.append(
            dict(
                a=a1,
                b=a2,
                mpt_equal=int(px.loc[a1].eq(px.loc[a2]).sum()),
                phylo_cosine=x @ y / np.linalg.norm(x) / np.linalg.norm(y),
            )
        )
    save("public_model_checks", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    if not expanded.ARCHIVE.is_file():
        parser.error("Place data.zip beside rebuild.py.")
    if not __debug__:
        parser.error("Run Python without -O so validation checks remain active.")
    parser.add_argument("--out", type=Path, default=BASE / "rebuilt")
    destination = parser.parse_args().out
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        parser.error("Choose an empty output directory with --out.")
    run(destination)
    expanded.run(destination)
    multiview.run(destination)
    print(f"Rebuilt {len(list(destination.glob('*.csv')))} tables in {destination}")
