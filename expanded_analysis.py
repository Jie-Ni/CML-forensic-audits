"""Student-level comparisons from the independent calibration and test panels."""

import itertools
import math
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.special import ndtr
from scipy.stats import beta, rankdata

ARCHIVE = Path(__file__).with_name("data.zip")
BASE = "results"
NEW = "expanded"
T = ["Q", "I", "L"]
NEG = ["Human", "Self", "Reward", "Outside", "Public"]
NAMES = NEG + T
SEED = 27765
REPS = 10000


def read(key: str) -> pd.DataFrame:
    with ZipFile(ARCHIVE) as z:
        buf = BytesIO(z.read(key))
    if key.endswith(".parquet"):
        return pd.read_parquet(buf)
    return pd.read_csv(buf, keep_default_na=False, float_precision="round_trip")


def roster(group: str) -> pd.DataFrame:
    table = read(f"{group}/students.csv")
    if group == BASE:
        table["split"] = "test"
    return table


def add_question(df: pd.DataFrame) -> pd.DataFrame:
    lookup = read("questions.csv").set_index("prompt_id").question_id
    assert lookup.index.is_unique
    df["question_id"] = df.prompt_id.map(lookup)
    assert df.question_id.notna().all()
    return df


def scores(group: str) -> pd.DataFrame:
    s = read(f"{group}/scores.parquet")
    assert s.n_tokens.gt(0).all() and s.assistant_start.ge(0).all()
    assert np.isfinite(s.sum_lp).all() and s.sum_lp.lt(0).all()
    assert not s.duplicated(["trace_id", "scorer_id"]).any()
    return s


def responses(group: str) -> pd.DataFrame:
    df = add_question(read(f"{group}/responses.parquet"))
    assert df.trace_id.is_unique and df.unicode_chars.gt(0).all()
    if group == NEW:
        df["panel"] = df.student_id.map(roster(NEW).set_index("student_id").panel)
        df["decoder"] = "T0.6"
    return df


def pairs(traces: pd.Series) -> pd.DataFrame:
    links = read("pairs.parquet")
    return links[links.student_trace_id.isin(traces)]


def queries() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mpt = add_question(read("mpt.parquet"))
    public = read("models.csv").query('max_new_tokens=="1"').model_id
    mask = mpt.model_id.isin(public)
    assert set(mpt.loc[mask, "model_id"]) == set(public)
    ph = add_question(read("phylo.parquet"))
    ph["ended_early"] = (ph.first_four_chars.str.len() < 4).astype(int)
    return mpt[mask], mpt[~mask], ph


def save(dest: Path, name: str, table: pd.DataFrame | list) -> None:
    pd.DataFrame(table).to_csv(
        dest / (name + ".csv"), index=False, float_format="%.17g", lineterminator="\n"
    )


def binomial(k: int, n: int, error: float = 0.05) -> tuple[float, float]:
    return (
        float(beta.ppf(error / 2, k, n - k + 1)) if k else 0.0,
        float(beta.ppf(1 - error / 2, k + 1, n - k)) if k < n else 1.0,
    )


def rates(z: pd.DataFrame, history: list[str], col: str) -> tuple[int, int, float, float]:
    """Conservative equal-weight interval using simultaneous binomial intervals."""
    counts = [z.loc[z.history == g, col].to_numpy() for g in history]
    bounds = [binomial(int(x.sum()), len(x), 0.05 / len(counts)) for x in counts]
    assert all(len(x) == len(counts[0]) for x in counts)
    return (
        int(sum(x.sum() for x in counts)),
        sum(len(x) for x in counts),
        *np.mean(bounds, axis=0).tolist(),
    )


def area(x: np.ndarray, y: np.ndarray) -> float:
    pooled = np.r_[x, y]
    return float((rankdata(pooled)[: len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))


def percentile(x: np.ndarray) -> tuple[float, float]:
    return tuple(np.quantile(x, [0.025, 0.975]))


def read_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    t = responses(NEW)
    s = scores(NEW)
    students = roster(NEW).set_index("student_id")
    p = pairs(t.trace_id)
    a = responses(BASE)
    orig = scores(BASE)
    assert len(t) == len(p) == 247000 and len(s) == 988000 and len(students) == 1235
    assert students.index.is_unique and students.training_instance_id.is_unique
    assert students.split.isin(["test", "calibration"]).all()
    assert (
        t.trace_id.is_unique
        and p.student_trace_id.is_unique
        and set(t.trace_id) == set(p.student_trace_id)
    )
    assert (
        set(t.student_id) == set(students.index)
        and t.panel.eq(t.student_id.map(students.panel)).all()
    )
    assert t[["blank", "think", "correct"]].isin([0, 1]).all().all()
    assert np.isfinite(t.self_nll_sum).all() and t.self_nll_sum.ge(0).all()
    assert set(s.scorer_id) == set(T + ["S"]) and set(s.trace_id) == set(t.trace_id)
    assert not t.duplicated(["student_id", "question_id"]).any()
    assert t.groupby("student_id").question_id.nunique().eq(200).all()
    assert len(t.query('panel=="B_GSM8K"')) == 229000
    assert len(t.query('panel=="F_objective"')) == 18000
    cfg = students.query('panel=="B_GSM8K"')
    cal = cfg[cfg.split == "calibration"]
    test = cfg[cfg.split == "test"]
    assert cfg.train_seed.is_unique and len(cfg) == 1145
    assert cal.history.value_counts().to_dict() == dict.fromkeys(NEG, 99)
    assert test.history.value_counts().to_dict() == {
        **dict.fromkeys(NEG, 100),
        **dict.fromkeys(T, 50),
    }
    f = students.query('panel=="F_objective"')
    assert f.groupby(["update", "history", "lambda"]).size().eq(3).all()
    assert set(f["lambda"]) == {0, 0.01, 0.03, 0.1, 0.3} and set(f["update"]) == {"LoRA", "Full"}
    assert f.pair_id.nunique() == 9 and f.groupby("pair_id").train_seed.nunique().eq(1).all()
    assert (
        f.groupby("pair_id").history.nunique().eq(1).all()
        and not f.duplicated(["pair_id", "update", "lambda"]).any()
    )
    assert not set(cfg.train_seed) & set(f.train_seed)
    q = read("questions.csv")
    assert set(t.question_id) == set(q.loc[q.task.eq("GSM8K"), "question_id"])
    t = t.set_index("trace_id")
    ref = a[a.panel == "E_ref"].set_index("trace_id")
    links = p.set_index("student_trace_id").loc[t.index]
    assert links.reference_trace_id.map(ref.student_id).eq("ref_verified").all()
    for name in ["question_id", "prompt_id"]:
        assert links.reference_trace_id.map(ref[name]).eq(t[name]).all()
    assert links.reference_trace_id.nunique() == 200
    assert set(links.reference_trace_id) == set(ref.index[ref.student_id == "ref_verified"])
    t["reference_trace_id"] = links.reference_trace_id
    packed = pd.concat([orig[orig.trace_id.isin(ref.index)], s], ignore_index=True)
    packed["per_token"] = packed.sum_lp / packed.n_tokens
    per = packed.pivot(index="trace_id", columns="scorer_id", values="per_token")[T + ["S"]]
    path = packed.pivot(index="trace_id", columns="scorer_id", values="sum_lp")[T + ["S"]]
    assert (
        per.loc[t.index].notna().all().all()
        and per.loc[links.reference_trace_id].notna().all().all()
    )
    t["length"] = s[s.scorer_id == "S"].set_index("trace_id").n_tokens
    byid = t.student_id
    base = per.loc[links.reference_trace_id].set_axis(t.index)
    tok = per.loc[t.index]
    contrasts = tok - base
    delta = path.loc[t.index] - path.loc[links.reference_trace_id].set_axis(t.index)
    chars = path.loc[t.index].div(t.unicode_chars, axis=0) - path.loc[links.reference_trace_id].div(
        ref.loc[links.reference_trace_id, "unicode_chars"], axis=0
    ).set_axis(t.index)
    t["HS"] = t.self_nll_sum
    t["HR"] = links.reference_trace_id.map(ref.self_nll_sum)
    t["E"] = t.HR - t.HS
    t["U"] = contrasts[T].max(axis=1)
    t["trace_positive"] = t.U.gt(0).astype(int)
    h = students.join(
        t.groupby(byid)[
            [
                "correct",
                "length",
                "steps",
                "step_label",
                "blank",
                "think",
                "unicode_chars",
                "HS",
                "HR",
                "E",
                "U",
                "trace_positive",
            ]
        ].mean()
    )
    h["response_hits"] = t.groupby(byid).trace_positive.sum()
    for prefix, z in [
        ("r", contrasts),
        ("raw_", tok),
        ("u", tok[T].sub(tok.S, axis=0)),
        ("A", delta),
        ("K", delta.sub(t.E, axis=0)),
        ("char_", chars),
    ]:
        mean = z.groupby(byid).mean()
        h = h.join(mean.add_prefix(prefix))
        h[prefix + "max"] = mean[T].max(axis=1)
        h[prefix + "leader"] = mean[T].idxmax(axis=1)
        h[prefix + "ties"] = mean[T].eq(h[prefix + "max"], axis=0).sum(axis=1)
        h[prefix.rstrip("_") + "_correct"] = h[prefix + "leader"].eq(h.history) & h[
            prefix + "ties"
        ].eq(1)
    h["D"] = h.rmax
    h["raw"] = h.raw_max
    h["surplus"] = h.umax
    h["base"] = h.raw_S
    h["reversed"] = -h.surplus
    h["absolute"] = h[["u" + x for x in T]].abs().max(axis=1)
    h["residual"] = h.Kmax
    h["path"] = h.Amax
    h["entropy"] = h.E
    assert np.allclose(h.Kmax, h.Amax - h.E)
    assert np.all(h.U >= h.D - 1e-12)
    return h, t, ref, per, a


def comparisons(destination: Path, a: pd.DataFrame) -> pd.DataFrame:
    """Candidate-set MPT (Algorithm 1), score margin and prefix cosine similarity."""
    x, m, ph = queries()
    original = a[(a.panel == "A_GSM8K") & (a.decoder == "greedy")]
    check = m.merge(
        original[["student_id", "question_id", "prompt_id"]],
        left_on=["model_id", "question_id", "prompt_id"],
        right_on=["student_id", "question_id", "prompt_id"],
        validate="m:1",
    )
    assert len(check) == 2400
    ids = set(roster(NEW).query('panel=="B_GSM8K"').student_id) | set(original.student_id)
    assert len(m) == 231400 and set(m.model_id) == ids and len(x) == 4600
    aa = m.pivot(index="model_id", columns="question_id", values="raw_bytes_hex")
    bb = x.pivot(index="model_id", columns="question_id", values="raw_bytes_hex")
    assert aa.shape == (1157, 200) and not aa.isna().any().any() and aa.columns.equals(bb.columns)
    order = T + sorted(set(bb.index) - set(T))
    counts = pd.DataFrame({name: aa.eq(bb.loc[name], axis=1).sum(axis=1) for name in order})
    counts.index.name = "student_id"
    save(destination, "mpt_matches", counts.reset_index())
    out = pd.DataFrame(index=counts.index)
    out["mpt_candidate"] = counts[T].max(axis=1)
    out["mpt_external"] = counts[order[3:]].max(axis=1)
    out["mpt_margin"] = (out.mpt_candidate - out.mpt_external) / 200
    out["mpt_choice"] = counts[T].idxmax(axis=1)
    out.loc[counts[T].eq(out.mpt_candidate, axis=0).sum(axis=1) != 1, "mpt_choice"] = "tie"
    values = counts.to_numpy()
    winner = np.argmax(values, axis=1)
    sorted_hits = np.sort(values, axis=1)
    best = sorted_hits[:, [-1]]
    others = sorted_hits[:, :-1]
    pool = (best + others) / 400
    den = np.sqrt(pool * (1 - pool) * 2 / 200)
    z = np.divide((best - others) / 200, den, out=np.zeros_like(den), where=den > 0)
    pv = np.sort(ndtr(-z), axis=1)
    holm = np.minimum(1.0, np.max(pv * np.arange(pv.shape[1], 0, -1), axis=1))
    is_top = (winner < 3) & (sorted_hits[:, -1] > sorted_hits[:, -2])
    out["mpt_top"] = is_top
    out["mpt_p"] = np.where(is_top, holm, 1.0)
    out["MPT_native"] = (out.mpt_p <= 0.01).astype(int)
    out["MPT_native05"] = (out.mpt_p <= 0.05).astype(int)
    out["MPT_holm"] = -out.mpt_p
    assert len(ph) == 232000 and set(ph.model_id) == set(ids) | set(T)
    assert ph.groupby(["model_id", "question_id"]).draw_id.nunique().eq(20).all()
    assert ph.groupby("model_id").question_id.nunique().eq(10).all()
    assert set(ph.question_id) == {"gsm8k-" + str(j) for j in range(9, 200, 20)}
    tags = pd.MultiIndex.from_frame(ph[["question_id", "first_four_chars", "ended_early"]])
    alleles, _ = pd.factorize(tags, sort=True)
    mi, models = pd.factorize(ph.model_id, sort=True)
    freq = coo_matrix((np.ones(len(ph), dtype=np.int64), (mi, alleles))).tocsr()
    cand = freq[models.get_indexer(T)]
    numer = (freq @ cand.T).toarray()
    norm = np.sqrt(np.asarray(freq.multiply(freq).sum(axis=1)).ravel())
    cos = numer / (norm[:, None] * norm[models.get_indexer(T)])
    phsim = pd.DataFrame(cos, index=models, columns=T).loc[out.index]
    out = out.join(phsim.add_prefix("phy_"))
    out["phylo"] = phsim.max(axis=1)
    out["phy_choice"] = phsim.idxmax(axis=1)
    out["phy_ties"] = phsim.eq(out.phylo, axis=0).sum(axis=1)
    assert out.index.is_unique and not out.isna().any().any()
    save(destination, "query_scores", out.reset_index())
    return out


def p_set(z: np.ndarray, controls: pd.DataFrame, col: str) -> np.ndarray:
    """Maximum upper-tail plus-one rank across the five negative histories."""
    ranks = []
    for label in NEG:
        pool = np.sort(controls.loc[controls.history == label, col].to_numpy())
        assert len(pool) == 99 and np.isfinite(pool).all()
        ranks.append((1 + len(pool) - np.searchsorted(pool, z, side="left")) / (1 + len(pool)))
    return np.max(ranks, axis=0)


def threshold(test: pd.DataFrame, cal: pd.DataFrame, col: str) -> pd.Series:
    q = p_set(test[col].to_numpy(), cal, col)
    flag = q <= 0.01
    assert np.array_equal(flag, test[col].to_numpy() > cal[col].max())
    return pd.Series(q, index=test.index)


def bootstrap(z: pd.DataFrame, cols: list[str], neg: list[str], pos: list[str]) -> pd.DataFrame:
    """Resample complete students within training history. Use common draws across methods."""
    frame = pd.concat([z[z.history == k] for k in pos + neg])
    x = frame[cols].to_numpy()
    sizes = [int((frame.history == k).sum()) for k in pos + neg]
    n = sum(sizes[: len(pos)])
    den = n * (len(frame) - n)
    rng = np.random.default_rng(SEED)
    result = np.zeros((REPS, len(cols)))
    for off in range(0, REPS, 250):
        m = min(REPS - off, 250)
        idx = np.hstack(
            [
                rng.integers(start, start + size, size=(m, size))
                for start, size in zip(np.cumsum([0] + sizes), sizes)
            ]
        )
        for j in range(len(cols)):
            ranks = rankdata(x[idx, j], axis=1)
            result[off : off + m, j] = (ranks[:, :n].sum(axis=1) - n * (n + 1) / 2) / den
    return pd.DataFrame(result, columns=cols)


def original_grid(
    dest: Path, queries: pd.DataFrame, t: pd.DataFrame, ref: pd.DataFrame, per: pd.DataFrame
) -> None:
    df = pd.read_csv(dest / "student_derived.csv", float_precision="round_trip")
    df = df[(df.panel == "A_GSM8K") & (df.decoder == "T0.6")].copy().set_index("student_id")
    df = df.join(queries, how="left")
    df["raw"] = df.max_t
    df["signed"] = df[["t" + x for x in T]].max(axis=1) + df.BS
    assert df.mpt_margin.notna().all() and df.phylo.notna().all()
    save(dest, "original_students_compared", df.reset_index())
    comb = np.array(list(itertools.product(range(3), repeat=3)))
    w, count = np.unique(np.eye(3, dtype=int)[comb].sum(axis=1), axis=0, return_counts=True)
    out = []
    for label, types in [("all", T)] + [(k, [k]) for k in T]:
        z = pd.concat([df[df.src == k].sort_values("run") for k in types + ["H"]])
        grid = np.array(list(itertools.product(range(len(w)), repeat=len(types) + 1)))
        freq = count[grid].prod(axis=1)
        weights = w[grid]
        plus = weights[:, :-1].reshape(len(grid), -1)
        minus = weights[:, -1]
        for key in ["D", "raw", "signed", "mpt_margin", "phylo", "length", "MPT_holm"]:
            a, b = z[key].to_numpy()[:-3], z[key].to_numpy()[-3:]
            hit = (a[:, None] > b).astype(float) + 0.5 * (a[:, None] == b)
            values = ((plus @ hit) * minus).sum(axis=1) / (len(a) * len(b))
            lo, hi = percentile(np.repeat(values, freq))
            out.append(
                dict(
                    group=label,
                    method=key,
                    npos=len(a),
                    nneg=len(b),
                    auc=area(a, b),
                    low=lo,
                    high=hi,
                )
            )
    save(dest, "original_queries", out)
    rr = pd.read_csv(dest / "alternative_students.csv", float_precision="round_trip")
    leaders = []
    for case, z in rr[rr.src != "H"].groupby("setting"):
        leaders.append(
            dict(
                setting=case,
                positive=int((z.D > 0).sum()),
                n=len(z),
                correct=int((z.top_r == z.src).sum()),
            )
        )
    save(dest, "original_leaders", leaders)
    observed = per.loc[t.index, T].to_numpy()
    assert (
        np.all(t.reference_trace_id.map(ref.student_id) == "ref_verified")
        and np.isfinite(observed).all()
    )


def student_panel(
    dest: Path, h: pd.DataFrame, queries: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    z = h[h.panel == "B_GSM8K"].join(queries)
    assert z.phylo.notna().all() and z.mpt_margin.notna().all()
    u = z[["u" + k for k in T]]
    iu = z.split == "calibration"
    # Freeze the scale on the separate original panel before any expanded calibration.
    ar = responses(BASE)
    ac = ar[
        (ar.panel == "A_GSM8K") & (ar.decoder == "T0.6") & ar.student_id.str.startswith("ctrlC")
    ]
    assert len(ac) == 600
    ss = scores(BASE)
    base_score = (
        ss.assign(tok=ss.sum_lp / ss.n_tokens)
        .pivot(index="trace_id", columns="scorer_id", values="tok")
        .loc[ac.trace_id]
    )
    us = base_score[T].sub(base_score.S, axis=0).add_prefix("u")
    z["two_sided"] = ((u - us.mean()) / us.std(ddof=1)).abs().max(axis=1)
    cal = z[iu].copy()
    test = z[~iu].copy()
    pos = test.history.isin(T)
    cols = [
        "D",
        "raw",
        "surplus",
        "reversed",
        "absolute",
        "two_sided",
        "base",
        "length",
        "blank",
        "U",
        "mpt_margin",
        "MPT_holm",
        "phylo",
        "path",
        "entropy",
        "residual",
        "char_max",
    ]
    uncal = ["MPT_native", "MPT_native05"]
    methods = []
    groups = []
    results = []
    cutoffs = []
    dist = []
    boot = bootstrap(test, cols, NEG, T)
    diag = []
    for label in NAMES:
        zz = test[test.history == label]
        row = dict(history=label, n=len(zz))
        for k in [
            "length",
            "correct",
            "step_label",
            "steps",
            "blank",
            "think",
            "HS",
            "HR",
            "E",
            "D",
            "U",
            "rQ",
            "rI",
            "rL",
            "rS",
            "KQ",
            "KI",
            "KL",
            "AQ",
            "AI",
            "AL",
            "r_correct",
            "raw_correct",
            "A_correct",
            "char_correct",
        ]:
            row[k] = zz[k].mean()
        row["above_zero"] = int((zz.D > 0).sum())
        row["above_zero_U"] = int((zz.U > 0).sum())
        row["positive_responses"] = int(zz.response_hits.sum())
        row["total_responses"] = int(200 * len(zz))
        row["threshold_hits"] = int((zz.D > cal.D.max()).sum())
        row["human_only_hits"] = int((zz.D > cal[cal.history == "Human"].D.max()).sum())
        row["cal_max"] = cal[cal.history == label].D.max() if label in NEG else np.nan
        row["low"], row["high"] = binomial(row["threshold_hits"], len(zz))
        row["zero_low"], row["zero_high"] = binomial(row["above_zero"], len(zz))
        groups.append(row)
        for key in [
            "D",
            "U",
            "rQ",
            "rI",
            "rL",
            "length",
            "correct",
            "blank",
            "think",
            "E",
            "KQ",
            "KI",
            "KL",
            "rS",
        ]:
            zc = zz[key]
            dist.append(
                dict(
                    history=label,
                    measure=key,
                    n=len(zc),
                    mean=zc.mean(),
                    sd=zc.std(ddof=1),
                    minimum=zc.min(),
                    q05=zc.quantile(0.05),
                    median=zc.median(),
                    q95=zc.quantile(0.95),
                    maximum=zc.max(),
                    positive=int((zc > 0).sum()),
                )
            )
    for key in cols + uncal:
        direct = key in uncal
        result = dict(
            method=key,
            rule="native" if direct else "group rank",
            cal_max=np.nan if direct else cal[key].max(),
        )
        if direct:
            flag = test[key].astype(bool)
        else:
            prob = threshold(test, cal, key)
            test["p_" + key] = prob
            flag = prob <= 0.01
            for lab in NEG:
                pool = cal.loc[cal.history == lab, key]
                cutoffs.append(
                    dict(
                        method=key,
                        group=lab,
                        cn=len(pool),
                        maximum=pool.max(),
                        global_cutoff=cal[key].max(),
                        zero_count=int((pool > 0).sum()),
                    )
                )
        test["flag_" + key] = flag.astype(int)
        for tag, types in [("tp", T), ("fp", NEG)]:
            selected, cnt, lo, hi = rates(test, types, "flag_" + key)
            result[tag] = selected
            result[tag + "_n"] = cnt
            result[tag + "_lo"] = lo
            result[tag + "_hi"] = hi
        if not direct:
            result["auc"] = area(test.loc[pos, key].to_numpy(), test.loc[~pos, key].to_numpy())
            result["lo"], result["hi"] = percentile(boot[key].values)
            result["d_auc"] = (
                area(test.loc[pos, "D"].to_numpy(), test.loc[~pos, "D"].to_numpy()) - result["auc"]
            )
            result["d_lo"], result["d_hi"] = percentile((boot.D - boot[key]).values)
            result["nonhuman_auc"] = area(
                test.loc[pos, key].to_numpy(),
                test.loc[(~pos) & (test.history != "Human"), key].to_numpy(),
            )
        for g in NAMES:
            zz = test[test.history == g]
            hits = int(flag.loc[zz.index].sum())
            result[g] = hits
            low, high = binomial(hits, len(zz))
            results.append(
                dict(
                    method=key,
                    history=g,
                    n=len(zz),
                    positive=int((zz[key] > 0).sum()),
                    flagged=hits,
                    low=low,
                    high=high,
                    flags_percentage=100 * hits / len(zz),
                )
            )
        methods.append(result)
        if not direct:
            for item in T:
                tx = test[test.history == item][key].to_numpy()
                for comp in NEG:
                    ty = test[test.history == comp][key].to_numpy()
                    diag.append(dict(method=key, teacher=item, control=comp, auc=area(tx, ty)))
    save(dest, "calibration", cutoffs)
    save(dest, "student_comparisons", methods)
    save(dest, "per_history", results)
    save(dest, "student_distributions", dist)
    save(dest, "cohort_summary", groups)
    save(dest, "source_by_control", diag)
    save(dest, "calibration_students", cal.reset_index())
    save(dest, "test_students", test.reset_index())
    save(
        dest,
        "disagreements",
        test.loc[
            test.flag_D != test.flag_surplus, ["history", "flag_D", "flag_surplus", "D", "surplus"]
        ].reset_index(),
    )
    err = []
    for left in ["D", "surplus", "raw", "mpt_margin", "phylo"]:
        for right in ["D", "surplus", "raw", "mpt_margin", "phylo"]:
            for pop, mask in [("exposed", pos), ("controls", ~pos)]:
                l = test.loc[mask, "flag_" + left].astype(bool)
                r = test.loc[mask, "flag_" + right].astype(bool)
                err.append(
                    dict(
                        left=left,
                        right=right,
                        population=pop,
                        n=len(l),
                        both=int((l & r).sum()),
                        left_only=int((l & ~r).sum()),
                        right_only=int((r & ~l).sum()),
                        neither=int((~l & ~r).sum()),
                    )
                )
    save(dest, "paired_decisions", err)
    return test, cal


def expanded_checks(
    dest: Path,
    test: pd.DataFrame,
    cal: pd.DataFrame,
    h: pd.DataFrame,
    t: pd.DataFrame,
    ref: pd.DataFrame,
    per: pd.DataFrame,
) -> None:
    shift = []
    byid = []
    src_cols = ["r" + k for k in T]
    anchors = {}
    for name in ["verified", "int8", "prompt", "checkpoint"]:
        z = ref[ref.student_id == "ref_" + name]
        assert len(z) == z.question_id.nunique() == 200
        anchors[name] = per.loc[z.index, T].mean().to_numpy()
    for name, x in anchors.items():
        diff = anchors["verified"] - x
        newcal = (cal[src_cols].to_numpy() + diff).max(axis=1)
        new = (test[src_cols].to_numpy() + diff).max(axis=1)
        cut = cal.D.max()
        refit = newcal.max()
        if name == "verified":
            assert np.allclose(new, test.D, atol=1e-13, rtol=0)
        pos = test.history.isin(T)
        row = dict(
            reference=name, cutoff=cut, refit=refit, deltaQ=diff[0], deltaI=diff[1], deltaL=diff[2]
        )
        for label, limit in [("zero", 0.0), ("fixed", cut), ("refit", refit)]:
            row[label + "_tp"] = int((new[pos] > limit).sum())
            row[label + "_fp"] = int((new[~pos] > limit).sum())
            for group in NEG:
                row[label + "_" + group] = int((new[test.history == group] > limit).sum())
        shift.append(row)
        byid.extend(
            dict(student_id=k, history=kind, reference=name, D=score, cutoff=cut, refit=refit)
            for k, kind, score in zip(test.index, test.history, new)
        )
    save(dest, "reference_transfer", shift)
    save(dest, "reference_student_scores", byid)
    omission = []
    omit_detail = []
    for c in T:
        red = ["r" + k for k in T if k != c]
        for kind, columns in [("all", src_cols), ("removed", red)]:
            cut = cal[columns].max(axis=1).max()
            sample = test[test.history == c]
            d = sample[columns].max(axis=1)
            ctrl = test[~test.history.isin(T)][columns].max(axis=1)
            leaders = sample[columns].idxmax(axis=1).str[1]
            omission.append(
                dict(
                    source=c,
                    roster=kind,
                    cut=cut,
                    exposed=len(sample),
                    zero=int((d > 0).sum()),
                    frozen=int((d > cal.D.max()).sum()),
                    flagged=int((d > cut).sum()),
                    control_frozen=int((ctrl > cal.D.max()).sum()),
                    control_flags=int((ctrl > cut).sum()),
                    correct_first=int((leaders == c).sum()),
                )
            )
            omit_detail.extend(
                dict(
                    student_id=i,
                    source=c,
                    roster=kind,
                    D=dd,
                    cut=cut,
                    frozen_cut=cal.D.max(),
                    leader=ll,
                )
                for i, dd, ll in zip(sample.index, d, leaders)
            )
    save(dest, "expanded_omission", omission)
    save(dest, "expanded_omission_students", omit_detail)
    effects = []
    for a in T:
        tx = test[test.history == a]
        for b in NEG:
            ty = test[test.history == b]
            out = dict(teacher=a, control=b)
            for k in ["correct", "length", "steps", "blank", "E", "A" + a, "K" + a, "r" + a, "rS"]:
                name = k[:-1] if k in ["A" + a, "K" + a, "r" + a] else k
                out[name] = tx[k].mean() - ty[k].mean()
                out[name + "_auc"] = area(tx[k].values, ty[k].values)
            out["token_residual"] = out["r"] - out["rS"]
            assert abs(out["K"] - out["A"] + out["E"]) < 1e-9
            effects.append(out)
    save(dest, "expanded_decomposition", effects)
    diagnostics(dest, test, t)
    calibrated = test.D > cal.D.max()
    assert calibrated.eq(test.flag_D.astype(bool)).all()
    train = h[h.panel == "F_objective"].copy()
    train["p_D"] = threshold(train, cal, "D")
    train["flag_D"] = train.p_D.le(0.01)
    train["zero"] = train.D.gt(0)
    train["flag_surplus"] = threshold(train, cal, "surplus").le(0.01)
    train["flag_raw"] = threshold(train, cal, "raw").le(0.01)
    trained = []
    for (mode, lam), df in train.groupby(["update", "lambda"]):
        first = (
            train[(train["update"] == mode) & (train["lambda"] == 0)]
            .set_index("pair_id")
            .loc[df.pair_id]
        )
        assert np.array_equal(first.train_seed, df.train_seed)
        dd = df.D.to_numpy() - first.D.to_numpy()
        aa = df.correct.to_numpy() - first.correct.to_numpy()
        record = dict(
            update=mode,
            penalty=lam,
            n=len(df),
            mean_D=df.D.mean(),
            mean_U=df.U.mean(),
            mean_length=df.length.mean(),
            accuracy=df.correct.mean(),
            total_right=round(df.correct.sum() * 200),
            correct_leader=int(df.r_correct.sum()),
            zero=int(df.zero.sum()),
            flagged=int(df.flag_D.sum()),
            mean_change_D=dd.mean(),
            mean_change_accuracy=aa.mean(),
            lower_D=int((dd < 0).sum()),
            lost_flags=int((first.flag_D.to_numpy() & ~df.flag_D.to_numpy()).sum()),
            raw=int(df.flag_raw.sum()),
            surplus=int(df.flag_surplus.sum()),
        )
        for c in T:
            record["detect_" + c] = int(df.loc[df.history == c, "flag_D"].sum())
        trained.append(record)
    save(dest, "training_pairs", train.reset_index())
    save(dest, "adaptive_training", trained)
    compute = read("compute.csv")
    assert np.allclose(
        compute.n_students * compute.updates_per_student * compute.seconds_per_update / 3600,
        compute.training_gpu_hours,
        atol=5.1e-5,
        rtol=0,
    )
    compute["additional_scores"] = compute.n_students * compute.extra_teacher_scores_per_student
    save(dest, "cost", compute)
    review = []
    ar = responses(BASE)
    for group_name, rows, annotations in [
        ("initial", ar, roster(BASE)),
        ("extension", t.reset_index(), roster(NEW)),
    ]:
        tr = rows.merge(
            annotations[["student_id", "panel", "history", "split"]],
            on=["student_id", "panel"],
            validate="m:1",
        )
        tr = tr[tr.history != "Reference"].copy()
        for (k, dec, sp, role), df in tr.groupby(["panel", "decoder", "split", "history"]):
            review.append(
                dict(
                    sample=group_name,
                    panel=k,
                    decoder=dec,
                    split=sp,
                    group=role,
                    n=len(df),
                    blank=int(df.blank.sum()),
                    think=int(df.think.sum()),
                )
            )
    save(dest, "format_counts", review)


def run(dest: Path) -> None:
    h, t, ref, per, a = read_data()
    queries = comparisons(dest, a)
    original_grid(dest, queries, t, ref, per)
    test, cal = student_panel(dest, h, queries)
    expanded_checks(dest, test, cal, h, t, ref, per)


def diagnostics(dest: Path, test: pd.DataFrame, t: pd.DataFrame) -> None:
    strata = []
    for c in T:
        x = test[test.history == c]
        for setname in ["all"] + NEG:
            y = test[test.history.isin(NEG)] if setname == "all" else test[test.history == setname]

            def diff(key: str) -> np.ndarray:
                return np.subtract.outer(x[key].to_numpy(), y[key].to_numpy())

            denom = np.minimum.outer(x.length.to_numpy(), y.length.to_numpy())
            length = np.rint(np.abs(diff("length")) * 200) * 20 <= np.rint(denom * 200)
            accuracy = np.rint(np.abs(diff("correct")) * 200) <= 10
            visible = (diff("think") == 0) & (diff("blank") == 0)
            for kind, mask in [
                ("all", np.ones_like(length)),
                ("size_accuracy", length & accuracy),
                ("format_size_accuracy", length & accuracy & visible),
            ]:
                number = int(mask.sum())
                row = dict(
                    teacher=c,
                    control=setname,
                    match=kind,
                    pairs=number,
                    positive_students=int(mask.any(axis=1).sum()),
                    negative_students=int(mask.any(axis=0).sum()),
                )
                if number:
                    vectors = {
                        "tokens": diff("length"),
                        "accuracy": diff("correct"),
                        "E": diff("E"),
                        "A": diff("A" + c),
                        "K": diff("K" + c),
                        "r": diff("r" + c),
                        "D": diff("D"),
                        "KminusBase": diff("K" + c) - diff("KS"),
                        "rminusBase": diff("r" + c) - diff("rS"),
                    }
                    assert np.allclose(vectors["KminusBase"], diff("A" + c) - diff("AS"))
                    for name, v in vectors.items():
                        row[name] = v[mask].mean()
                        row[name + "_higher"] = int((v[mask] > 0).sum())
                strata.append(row)
    save(dest, "comparable_pairs", strata)
    levels = []
    for folder in [BASE, NEW]:
        df = responses(folder) if folder == BASE else t.reset_index()
        joined = df.merge(
            roster(folder)[["student_id", "panel", "history", "split"]],
            on=["panel", "student_id"],
            validate="m:1",
        )
        if folder == BASE:
            sel = joined[
                (joined.history != "Reference")
                & (joined.decoder == "T0.6")
                & (joined.panel == "A_GSM8K")
            ]
        else:
            sel = joined[(joined.split == "test") & (joined.panel == "B_GSM8K")]
        panel_scores = scores(folder)
        base = panel_scores[panel_scores.scorer_id == "S"].set_index("trace_id")
        base = base.sum_lp / base.n_tokens
        pos = sel.history.isin(T)
        subjects = sel.assign(
            rawbase=sel.trace_id.map(base),
            blankline=sel.blank.astype(int),
        )
        for k in ["rawbase", "blankline"]:
            levels.append(
                dict(
                    sample=folder,
                    feature=k,
                    level="response",
                    exposed=int(pos.sum()),
                    negative=int((~pos).sum()),
                    auc=area(subjects.loc[pos, k].values, subjects.loc[~pos, k].values),
                )
            )
    save(dest, "simple_diagnostics", levels)
    perm = []
    for k in ["D", "surplus", "phylo", "two_sided"]:
        a = test.loc[test.history.isin(T), k]
        b = test.loc[test.history.isin(NEG), k]
        if a.min() > b.max():
            denom = math.comb(len(a) + len(b), len(a))
            perm.append(
                dict(method=k, one_sided_numerator=1, denominator=str(denom), probability=1 / denom)
            )
    save(dest, "student_permutation", perm)
    # The additional negative student groups do not include omitted-source students.
    sub = test[test.history.isin(T)]
    info = []
    for col in ["r", "raw_", "A", "char_", "K"]:
        for lab in T:
            z = sub[sub.history == lab]
            key = col.rstrip("_") + "_correct"
            info.append(
                dict(
                    method=col,
                    teacher=lab,
                    n=len(z),
                    correct=int(z[key].sum()),
                    ties=int((z[col + "ties"] > 1).sum()),
                )
            )
    save(dest, "expanded_rank_units", info)
