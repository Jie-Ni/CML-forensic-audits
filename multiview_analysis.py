"""Reconstruct the fixed-question MTCR comparison from the per-trace score matrices."""

from pathlib import Path

import numpy as np
import pandas as pd
from expanded_analysis import read, roster, scores
from mtcr import fit, tail
from scipy.stats import beta

SOURCES = ["Q", "I", "L"]
CONTROLS = ["Human", "Self", "Reward", "Outside", "Public"]
UNITS = ["token", "path", "character"]
BLOCKS = [0, 1, 2, 4, 8, 16]


def load_panel() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    meta = read("multiview/trace_index.parquet").set_index("trace_id")
    scored = scores("multiview")
    assert len(meta) == 220224 and len(scored) == 660672
    assert meta.index.is_unique and not meta.duplicated(["student_id", "question_id"]).any()
    assert set(scored.trace_id) == set(meta.index) and set(scored.scorer_id) == set(SOURCES)
    assert meta.unicode_chars.gt(0).all()
    q = read("multiview/questions.csv").set_index("question_id")
    assert q.index.is_unique and len(q) == 384
    assert not q.duplicated(["source_dataset", "source_question_id"]).any()
    assert q.groupby(["split", "view"]).size().eq(12).all()
    meta["view"] = meta.question_id.map(q["view"])
    assert meta["view"].notna().all()
    assert (
        meta.question_id.map(q.split).eq("fit").equals(meta.d_role.isin(["fit", "fit_reference"]))
    )
    b = roster("expanded").query('panel=="B_GSM8K"').set_index("student_id").sort_index()
    meta["history"] = meta.student_id.map(b.history)
    ref_mask = meta.d_role.isin(["fit_reference", "eval_reference"])
    assert meta.history.isna().equals(ref_mask) and ref_mask.equals(meta.reference_trace_id.isna())
    meta.loc[ref_mask, "history"] = "Reference"
    linked = meta[meta.history != "Reference"]
    ref = meta.loc[linked.reference_trace_id]
    assert len(linked) == 219840 and ref.history.eq("Reference").all()
    assert np.array_equal(linked.question_id, ref.question_id)
    assert linked.groupby(["student_id", "view"]).size().eq(12).all()
    students = (
        linked[["student_id", "history", "d_role"]]
        .drop_duplicates()
        .set_index("student_id")
        .sort_index()
    )
    assert students.index.is_unique and len(students) == 1145
    assert b.index.equals(students.index)
    assert b.split.eq("calibration").equals(students.d_role.eq("calibration"))
    for role, n in [("fit", 20), ("calibration", 99), ("test", 80)]:
        for h in CONTROLS:
            assert ((students.d_role == role) & (students.history == h)).sum() == n
    for h in SOURCES:
        assert ((students.d_role == "test") & (students.history == h)).sum() == 50
    return meta, scored, students


def uncapped(scored: pd.DataFrame) -> pd.DataFrame:
    edits = read("multiview/uncapped.csv")
    result = scored.copy()
    for row in edits.itertuples():
        pick = (result.trace_id == row.trace_id) & (result.scorer_id == row.scorer_id)
        assert pick.sum() == 1
        assert result.loc[pick, "sum_lp"].item() / result.loc[pick, "n_tokens"].item() == -0.028
        result.loc[pick, "sum_lp"] = row.uncapped_sum_lp
    assert (result.sum_lp != scored.sum_lp).sum() == len(edits) == 2
    return result


def views(s: pd.DataFrame, meta: pd.DataFrame, u: pd.DataFrame, unit: str) -> np.ndarray:
    values = s.sum_lp
    if unit == "token":
        values = values / s.n_tokens
    elif unit == "character":
        values = values / s.trace_id.map(meta.unicode_chars)
    else:
        assert unit == "path"
    table = s.assign(score=values).pivot(index="trace_id", columns="scorer_id", values="score")[
        SOURCES
    ]
    pair = meta[meta.reference_trace_id.notna()]
    delta = table.loc[pair.index] - table.loc[pair.reference_trace_id].set_axis(pair.index)
    by_view = delta.groupby([pair.student_id, pair["view"]]).mean().sort_index()
    assert by_view.index.equals(pd.MultiIndex.from_product([u.index, range(1, 17)]))
    return by_view.to_numpy().reshape(len(u), 16, len(SOURCES))


def ranks(x: np.ndarray, students: pd.DataFrame) -> np.ndarray:
    groups = {h: x[(students.d_role == "calibration") & students.history.eq(h)] for h in CONTROLS}
    return tail(x, groups)


def compare(expected: pd.Series, actual: np.ndarray) -> None:
    if expected.dtype.kind == "f":
        np.testing.assert_allclose(expected.to_numpy(), actual, rtol=1e-10, atol=1e-12)
    else:
        assert (expected.to_numpy() == actual).all(), expected.name


def length_only(s: pd.DataFrame, meta: pd.DataFrame, u: pd.DataFrame) -> pd.DataFrame:
    counts = s.pivot(index="trace_id", columns="scorer_id", values="n_tokens")[SOURCES]
    counts["characters"] = meta.unicode_chars
    means = counts.groupby(meta.student_id).mean()
    positive = u[(u.d_role == "test") & u.history.isin(SOURCES)]
    out = []
    for key in [*SOURCES, "characters"]:
        x = means.loc[positive.index, key].to_numpy()
        y = positive.history.to_numpy()
        diff = np.abs(x[:, None] - x[None, :])
        np.fill_diagonal(diff, np.inf)
        closest = diff.argmin(axis=1)
        assert all(len(set(y[z == z.min()])) == 1 for z in diff)
        for i, student in enumerate(positive.index):
            out.append(
                dict(
                    student_id=student,
                    source=y[i],
                    length_unit=key,
                    mean_length=x[i],
                    nearest_student=positive.index[closest[i]],
                    prediction=y[closest[i]],
                    correct=int(y[i] == y[closest[i]]),
                )
            )
    return pd.DataFrame(out)


def summarize(
    s: pd.DataFrame, meta: pd.DataFrame, u: pd.DataFrame, stored: bool
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pf = read("multiview/profiles.csv").set_index(["unit", "blocks", "block_id", "scorer_id"])
    dec = read("multiview/decisions.parquet")
    assert pf.index.is_unique and len(pf) == 279
    assert (
        len(dec) == 30200
        and not dec.duplicated(
            ["candidate_list", "variant", "student_id", "unit", "blocks", "scorer_id"]
        ).any()
    )
    test = u.d_role.eq("test").to_numpy()
    calibration = u.d_role.eq("calibration").to_numpy()
    hist = u.history.to_numpy()
    positive = test & np.isin(hist, SOURCES)
    negative = test & ~positive
    n_profiles, n_decisions = 0, 0
    rows, student_rows, sources = [], [], []
    token_leaders = {}
    for unit in UNITS:
        v = views(s, meta, u, unit)
        raw = v.mean(axis=1)
        full = raw.max(axis=1)
        frozen = full[calibration].max()
        flags = ranks(full, u) <= 0.01
        assert np.array_equal(flags, full > frozen)
        for k in BLOCKS:
            if k:
                b = v.reshape(len(u), k, 16 // k, 3).mean(axis=2).transpose(0, 2, 1)
                groups = {h: b[(u.d_role == "fit").to_numpy() & (hist == h)] for h in CONTROLS}
                profile = fit(groups)
                subset = pf.loc[[(unit, k, j, c) for j in range(1, k + 1) for c in SOURCES]]
                compare(subset.fit_mean, profile.mean.T.ravel())
                compare(subset.fit_sd, profile.scale.T.ravel())
                n_profiles += len(subset)
                z = profile.transform(b)
            else:
                z = raw.copy()
            five_group_p = np.column_stack([ranks(scores, u) for scores in z.T])
            leaders = np.array(SOURCES)[z.argmax(axis=1)]
            if unit == "token":
                token_leaders[k] = leaders
            match = hist == leaders
            rows.append(
                dict(
                    input="stored" if stored else "uncapped",
                    unit=unit,
                    blocks=k,
                    cutoff=frozen,
                    detected=sum(positive & flags),
                    false_flags=sum(negative & flags),
                    correct=sum(positive & match),
                    changed_vs_token=sum(positive & (leaders != token_leaders[k])),
                    named=0,
                )
            )
            for h in SOURCES + CONTROLS:
                sub = test & (hist == h)
                sources.append(
                    dict(
                        unit=unit,
                        blocks=k,
                        history=h,
                        students=sum(sub),
                        flagged=sum(sub & flags),
                        correct=sum(sub & match) if h in SOURCES else "",
                        changed_vs_token=(
                            sum(sub & (leaders != token_leaders[k])) if h in SOURCES else ""
                        ),
                    )
                )
            for i in np.flatnonzero(test):
                student_rows.append(
                    dict(
                        unit=unit,
                        blocks=k,
                        student_id=u.index[i],
                        history=hist[i],
                        D=full[i],
                        flag=int(flags[i]),
                        leader=leaders[i],
                        abstain=1,
                    )
                )
            relevant = dec[dec.unit.eq(unit) & dec.blocks.eq(k)]
            for (_, candidates), part in relevant.groupby(["variant", "candidate_list"]):
                ii = u.index.get_indexer(part.student_id)
                c = pd.Index(SOURCES).get_indexer(part.scorer_id)
                names = candidates.split(",")
                cols = [SOURCES.index(name) for name in names]
                assert min(ii) >= 0 and min(c) >= 0 and test[ii].all()
                assert set(part.scorer_id) == set(names)
                leader = np.array(names)[z[:, cols].argmax(axis=1)]
                d = raw[:, cols].max(axis=1)
                p = ranks(d, u)
                # Rival calibration is absent. The available ranks alone preclude naming.
                assert five_group_p[:, cols].min() > 0.01 / len(names)
                outputs = {
                    "leader": leader[ii],
                    "flag": p[ii] <= 0.01,
                    "p_set": p[ii],
                    "p_c": five_group_p[ii, c],
                    "set_cutoff": frozen,
                    "name_cutoff": 0.01 / len(names),
                    "abstain": 1,
                }
                if stored:
                    outputs.update({"r_c": raw[ii, c], "z_c": z[ii, c], "D": d[ii]})
                for name, values in outputs.items():
                    compare(part[name], values)
                n_decisions += len(part)
    assert n_profiles == len(pf) and n_decisions == len(dec)
    return pd.DataFrame(rows), pd.DataFrame(sources), pd.DataFrame(student_rows)


def paired_changes(outcomes: pd.DataFrame) -> pd.DataFrame:
    positive = outcomes[outcomes.history.isin(SOURCES)]
    ans = []
    for unit, g in positive.groupby("unit"):
        wide = g.pivot(index=["student_id", "history"], columns="blocks", values="leader")
        y = wide.index.get_level_values("history")
        was_correct = wide[1].eq(y)
        now_correct = wide[16].eq(y)
        for h in [*SOURCES, "all"]:
            sub = (y == h) if h != "all" else np.ones(len(y), dtype=bool)
            k = int((sub & now_correct).sum())
            n = int(sub.sum())
            bounds = (None, None)
            if h != "all":
                bounds = (
                    beta.ppf(0.025, k, n - k + 1) if k else 0,
                    beta.ppf(0.975, k + 1, n - k) if k < n else 1,
                )
            ans.append(
                dict(
                    unit=unit,
                    group=h,
                    n=n,
                    correct_1=int((sub & was_correct).sum()),
                    correct_16=k,
                    gained=int((sub & ~was_correct & now_correct).sum()),
                    lost=int((sub & was_correct & ~now_correct).sum()),
                    lower_16=bounds[0],
                    upper_16=bounds[1],
                )
            )
    return pd.DataFrame(ans)


def example(s: pd.DataFrame, meta: pd.DataFrame, u: pd.DataFrame) -> pd.DataFrame:
    v = views(s, meta, u, "token").transpose(0, 2, 1)
    p = fit({h: v[(u.d_role == "fit") & (u.history == h)] for h in CONTROLS})
    i = u.index.get_loc("b_test_Q_000")
    rows = []
    for j, h in enumerate(SOURCES):
        for k in range(16):
            z = (v[i, j, k] - p.mean[j, k]) / p.scale[j, k]
            rows.append(
                dict(
                    student_id=u.index[i],
                    scorer=h,
                    view=k + 1,
                    contrast=v[i, j, k],
                    fit_mean=p.mean[j, k],
                    fit_sd=p.scale[j, k],
                    contribution=z / 16,
                    final_Z=p.transform(v[i : i + 1])[0, j],
                )
            )
    return pd.DataFrame(rows)


def run(destination: Path) -> None:
    destination.mkdir(exist_ok=True, parents=True)
    meta, s, u = load_panel()
    primary, by_group, outcomes = summarize(s, meta, u, True)
    alt, alt_groups, alt_outcomes = summarize(uncapped(s), meta, u, False)
    pd.testing.assert_frame_equal(by_group, alt_groups)
    pd.testing.assert_frame_equal(outcomes.drop(columns=["D"]), alt_outcomes.drop(columns=["D"]))
    summary = pd.concat([primary, alt], ignore_index=True)
    for name, data in [
        ("summary", summary),
        ("by_group", by_group),
        ("paired", paired_changes(outcomes)),
        ("example", example(s, meta, u)),
        ("length", length_only(s, meta, u)),
    ]:
        data.to_csv(destination / ("mtcr_" + name + ".csv"), index=False)
