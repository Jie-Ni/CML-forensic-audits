"""Check calibration coverage, forced rankings and missing sources on fixed students."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

CONTROLS = ["Human", "Self", "Reward", "Outside", "Public"]
TEACHERS = ["Q", "I", "L"]


def gsm_checks(data: pd.DataFrame, out: Path) -> None:
    panels = data.loc[
        data.panel.isin(["gsm", "original12"])
        & data.decoder.eq("T0.6")
        & data.reference_condition.eq("verified")
    ].copy()
    students = panels.loc[panels.history.isin(TEACHERS) & panels.split.eq("test")].copy()
    scores = students[["r_Q", "r_I", "r_L"]].to_numpy()
    assert ((scores == scores.max(1, keepdims=True)).sum(1) == 1).all()
    students["first"] = np.array(TEACHERS)[scores.argmax(1)]
    assert students["first"].eq(students.lead).all()
    assert students.groupby("panel").size().to_dict() == {"gsm": 300, "original12": 9}
    students["correct_first"] = students["first"].eq(students.history)
    students[
        [
            "panel",
            "student_id",
            "history",
            "decoder",
            "n",
            "r_Q",
            "r_I",
            "r_L",
            "first",
            "correct_first",
        ]
    ].to_csv(out / "gsm_rankings.csv", index=False)
    x = panels.loc[panels.panel.eq("gsm") & ~panels.history.eq("Answer")].merge(
        pd.read_csv(out / "comparison_inputs.csv", float_precision="round_trip")[
            ["student_id", "MPT"]
        ],
        on="student_id",
        how="left",
        validate="one_to_one",
    )
    assert len(x) == 4780 and x.MPT.notna().all()
    x["Raw"] = x[["raw_Q", "raw_I", "raw_L"]].max(axis=1)
    x["CML"] = x[["r_Q", "r_I", "r_L"]].max(axis=1)
    assert np.allclose(x.CML, x.D, atol=1e-12, rtol=0)
    x["MPT"] = np.rint(200 * x.MPT).astype(int)
    cal = x.loc[x.split.eq("calibration")]
    test = x.loc[x.split.eq("test")]
    assert cal.groupby("history").size().eq(296).all()
    assert test.groupby("history").size().to_dict() == {
        **dict.fromkeys(CONTROLS, 600),
        **dict.fromkeys(TEACHERS, 100),
    }
    rows = []
    for key in ["CML", "Raw", "MPT"]:
        cut = {g: np.sort(cal.loc[cal.history.eq(g), key])[-2] for g in CONTROLS}
        for omit in ["None", *CONTROLS]:
            active = [g for g in CONTROLS if g != omit]
            u = max(cut[g] for g in active)
            accept = test[key].gt(u)
            flags = {g: int((accept & test.history.eq(g)).sum()) for g in CONTROLS}
            rows.append(
                dict(
                    method=key,
                    omitted=omit,
                    cutoff=u / 200 if key == "MPT" else u,
                    binding=",".join(g for g in active if cut[g] == u),
                    tp=int((accept & test.history.isin(TEACHERS)).sum()),
                    fp=sum(flags.values()),
                    **flags
                )
            )
    pd.DataFrame(rows).to_csv(out / "history_omission.csv", index=False)


def source_checks(data: pd.DataFrame, out: Path) -> None:
    mt = data.loc[data.panel.eq("mtcr")].reset_index(drop=True)
    views = np.load(out / "token_six.npy")[:, :, :3]
    assert views.shape == (len(mt), 16, 3) and mt.student_id.is_unique
    fit = views[mt.split.eq("fit")]
    assert len(fit) == 100 and (fit.std(0, ddof=1) > 0).all()
    raw = views.mean(1)
    assert np.allclose(raw, mt[["r_Q", "r_I", "r_L"]].values)
    z = ((views - fit.mean(0)) / fit.std(0, ddof=1)).mean(1)
    groups = {
        g: (mt.history.eq(g) & mt.split.eq("calibration")).to_numpy()
        for g in CONTROLS + TEACHERS + ["Unrelated", "Public3B", "Public1.5B"]
    }
    assert all(idx.sum() == 399 for idx in groups.values())
    results = []
    for source in TEACHERS:
        mask = (mt.history.eq(source) & mt.split.eq("test")).to_numpy()
        assert mask.sum() == 100
        cols = [j for j, t in enumerate(TEACHERS) if t != source]
        keys = np.array(TEACHERS)[cols]
        maximum = raw[mask][:, cols].max(1)
        profiles = z[mask][:, cols]
        winner = profiles.argmax(1)
        unique = (profiles == profiles.max(1, keepdims=True)).sum(1) == 1
        for scope in ["Full", "Reduced"]:
            pool = raw if scope == "Full" else raw[:, cols]
            d = pool.max(1)
            cutoff = max(np.sort(d[groups[g]])[-4] for g in CONTROLS)
            passed = maximum > cutoff
            for keep in [True, False]:
                ranks = []
                for j in cols:
                    eligible = [g for g in groups if g != TEACHERS[j] and (keep or g != source)]
                    counts = [np.sum(z[groups[g], j, None] >= z[mask, j], axis=0) for g in eligible]
                    ranks.append((1 + np.max(counts, axis=0)) / 400)
                pc = np.column_stack(ranks)
                qualifying = pc <= 0.01 / len(cols)
                named = (
                    passed
                    & unique
                    & (qualifying.sum(1) == 1)
                    & qualifying[np.arange(len(winner)), winner]
                )
                results.append(
                    pd.DataFrame(
                        dict(
                            student_id=mt.loc[mask, "student_id"].to_numpy(),
                            source=source,
                            set_calibration=scope,
                            source_rivals=keep,
                            cutoff=cutoff,
                            score=maximum,
                            set_flag=passed,
                            candidate_1=keys[0],
                            p_1=pc[:, 0],
                            candidate_2=keys[1],
                            p_2=pc[:, 1],
                            leader=keys[winner],
                            wrong_name=named,
                            decision=np.where(named, keys[winner], "abstain"),
                        )
                    )
                )
    detail = pd.concat(results, ignore_index=True)
    original = pd.read_csv(out / "mtcr_assignments.csv")
    original = original.loc[
        original.variant.eq("Source absent") & original.unit.eq("token") & original.blocks.eq(16)
    ].set_index("student_id")
    first = (
        detail.loc[detail.set_calibration.eq("Full") & detail.source_rivals]
        .set_index("student_id")
        .loc[original.index]
    )
    assert len(first) == 300 and first.set_flag.eq(original.derived_flag).all()
    assert (
        first.leader.eq(original.derived_leader).all() and first.wrong_name.eq(original.named).all()
    )
    detail.to_csv(out / "source_omission.csv", index=False)
    sums = (
        detail.groupby(["set_calibration", "source_rivals", "source"], sort=False)
        .agg(
            students=("student_id", "size"),
            cutoff=("cutoff", "first"),
            set_flags=("set_flag", "sum"),
            wrong_names=("wrong_name", "sum"),
        )
        .reset_index()
    )
    sums["abstentions"] = sums.students - sums.wrong_names
    sums.to_csv(out / "source_omission_summary.csv", index=False)


def run(out: Path) -> None:
    data = pd.read_csv(out / "student_derived.csv", low_memory=False, float_precision="round_trip")
    gsm_checks(data, out)
    source_checks(data, out)


if __name__ == "__main__":
    run(Path(os.environ.get("CML_OUT", Path(__file__).resolve().parent / "rebuilt")))
