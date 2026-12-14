"""Align each response with its own scorer, question, and reference draws."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

base_dir = Path(__file__).resolve().parent
import os

d = base_dir / "results"
w = Path(os.environ.get("CML_OUT", str(base_dir / "rebuilt")))
w.mkdir(parents=True, exist_ok=True)
o = w
s = pd.read_csv(d / "students.csv").set_index("student_id")
assert s.index.is_unique


def trace_ids(arr: pa.ChunkedArray) -> np.ndarray:
    assert pc.all(pc.starts_with(arr, "tr_")).as_py()
    is_new = pc.starts_with(arr, "tr_ctrlA_")
    extras = arr.filter(is_new)
    if len(extras):
        lut = {
            f"tr_ctrlA_d{di}_gsm8k-{qi}": 11000000 + di * 200 + qi
            for di in [1, 2]
            for qi in range(200)
        }
        extra_ids = np.array([lut[k] for k in extras.to_pylist()], dtype=np.int32)
        arr = pc.if_else(is_new, pa.scalar("tr_0", type=arr.type), arr)
    is_mtcr = pc.starts_with(arr, "tr_mtcr_")
    num = pc.if_else(is_mtcr, pc.utf8_slice_codeunits(arr, 8), pc.utf8_slice_codeunits(arr, 3))
    nums = pc.cast(num, pa.int32()).to_numpy()
    assert nums.min() >= 0 and nums.max() < 10000000
    out = np.where(is_mtcr.to_numpy(), nums + 10000000, nums).copy()
    if len(extras):
        out[is_new.to_numpy()] = extra_ids
    return out


def ids(arr: pa.ChunkedArray) -> np.ndarray:
    ix = trace_index[trace_ids(arr)]
    assert (ix >= 0).all()
    return ix


def code(arr: pa.ChunkedArray, keys: pa.Array) -> np.ndarray:
    index = pc.index_in(arr, value_set=keys)
    assert not index.null_count
    return index.to_numpy()


def vals(x: pa.ChunkedArray) -> np.ndarray:
    return x.to_numpy()


tr = pq.read_table(d / "traces.parquet")
n = len(tr)
idx = np.arange(n)
id_numbers = trace_ids(tr["trace_id"])
trace_index = np.full(int(id_numbers.max()) + 1, -1, dtype=np.int32)
trace_index[id_numbers] = idx
assert np.array_equal(trace_index[id_numbers], idx)
print("Distinct trace IDs", n, flush=True)
missing = set(tr["student_id"].unique().to_pylist()) - set(s.index)
assert not missing
print("All reference IDs resolved")
ss = pa.array(s.index.to_list())
sid = code(tr["student_id"], ss)
panels = tr["panel"].unique()
pcodes = code(tr["panel"], panels)
assert np.array_equal(pcodes, code(pa.array(s.panel.to_list()), panels)[sid])
questions = tr["question_id"].unique()
qid = code(tr["question_id"], questions)
decoders = tr["decoder"].unique()
dec = code(tr["decoder"], decoders)
valid = vals(tr["valid"]) == 1
assert valid.sum() == n - 1
isref = (s.history == "Reference").to_numpy()[sid]
print("references", isref.sum(), "invalid", idx[~valid])
sources = pc.unique(tr["task"])
print("MTCR question IDs by split")
for split in ("fit", "calibration", "test"):
    mask = ((s.panel == "mtcr") & (s.split == split) & (s.history != "Reference")).to_numpy()[sid]
    print(split, np.unique(qid[mask]).size)
    if split == "fit":
        fitq = np.unique(qid[mask])
    else:
        assert not np.intersect1d(fitq, qid[mask]).size
draw = vals(tr["draw_id"])
isorig = pcodes == panels.to_pylist().index("original12")
orig_ix = idx[isorig & (~isref)]
oi = np.full(n, -1, dtype=np.int32)
oi[orig_ix] = np.arange(len(orig_ix))
ref3 = np.full((len(orig_ix), 3), -1, dtype=np.int32)
assert len(orig_ix) == 7200
refs = {}
problems = []
from collections import Counter

for cond in ("verified", "int8", "prompt", "checkpoint"):
    gi = np.full(n, -1, dtype=np.int32)
    mismatch = Counter()
    n_pair = 0
    for batch in pq.ParquetFile(d / "pairs.parquet").iter_batches(batch_size=262144):
        frame = pa.Table.from_batches([batch])
        pair = frame.filter(pc.equal(frame["reference_condition"], cond))
        if not len(pair):
            continue
        stu = ids(pair["student_trace_id"])
        ref = ids(pair["reference_trace_id"])
        assert isref[ref].all() and not isref[stu].any()
        assert np.all(
            (pcodes[ref] == pcodes[stu])
            | (
                (pcodes[stu] == panels.to_pylist().index("objective"))
                & (sid[ref] == s.index.get_loc("gsm_ref"))
            )
        )
        assert np.all(valid[ref])
        if np.any(isorig[stu]):
            assert cond == "verified"
            ix = isorig[stu]
            i0 = oi[stu[ix]]
            dr = draw[ref[ix]].astype(int)
            assert (i0 >= 0).all() and ((dr >= 0) & (dr < 3)).all()
            assert (ref3[i0, dr] == -1).all() and np.unique(i0 * 3 + dr).size == len(i0)
            ref3[i0, dr] = ref[ix]
        sel = (~isorig[stu]) | (draw[ref] == 0)
        assert (gi[stu[sel]] == -1).all() and np.unique(stu[sel]).size == sel.sum()
        gi[stu[sel]] = ref[sel]
        n_pair += len(stu)
        for col, keys, values in [
            ("student_id", ss, sid),
            ("panel", panels, pcodes),
            ("question_id", questions, qid),
            ("decoder", decoders, dec),
        ]:
            assert np.array_equal(code(pair[col], keys), values[stu])
        bad = qid[stu] != qid[ref]
        if bad.any():
            diff = pd.DataFrame(
                dict(
                    student_id=s.index[sid[stu[bad]]],
                    student_question=np.asarray(questions.to_pylist())[qid[stu[bad]]],
                    ref_question=np.asarray(questions.to_pylist())[qid[ref[bad]]],
                    student_trace=stu[bad],
                    ref_trace=ref[bad],
                )
            )
            mismatch.update(s.iloc[sid[stu[bad]]].split)
            problems.append(diff)
    if cond == "verified":
        assert np.array_equal(gi >= 0, ~isref)
    else:
        assert np.array_equal(
            gi >= 0,
            (pcodes == panels.to_pylist().index("gsm"))
            & (dec == decoders.to_pylist().index("T0.6"))
            & ~isref,
        )
    refs[cond] = gi
    print("pairs", cond, n_pair, "question mismatch", mismatch, flush=True)
if problems:
    raise ValueError("A paired reference is for another question.")
assert (ref3 >= 0).all() and np.all(qid[ref3] == qid[orig_ix, None])
assert all(len(np.unique(ref3[:, ii])) == 200 for ii in range(3))
gi = refs["verified"]
del pair, frame, ref, stu
lps = np.full((n, 3), np.nan)
nt = np.zeros((n, 3), dtype=np.int32)
for j, c in enumerate("QIL"):
    sc = pq.read_table(d / "scores.parquet", filters=[("scorer_id", "=", c)])
    ix = ids(sc["trace_id"])
    want = valid if c in "QL" else np.ones(n, dtype=bool)
    assert np.all(np.bincount(ix, minlength=n) == want)
    assert np.all(nt[~want, j] == 0)
    nt[~want, j] = 1  # The corresponding log scores stay NaN and never enter any mean.
    lps[ix, j] = vals(sc["sum_lp"])
    nt[ix, j] = vals(sc["n_tokens"])
    del sc
assert np.isfinite(lps[valid]).all() and (nt > 0).all()
scb = pq.read_table(d / "scores.parquet", filters=[("scorer_id", "=", "qwen2.5-7b")])
bi = ids(scb["trace_id"])
assert np.array_equal(np.bincount(bi, minlength=n), isorig)
assert (vals(scb["n_tokens"]) > 0).all()
print(
    "base sum_lp positive",
    sum(vals(scb["sum_lp"]) > 0),
    "base nt discrepancies",
    sum(vals(scb["n_tokens"]) != vals(tr["base_tokens"])[bi]),
)
n_changed = vals(tr["unicode_chars"])
nll = vals(tr["self_nll_sum"])
mask = (dec == decoders.to_pylist().index("greedy")) & ~isref
print("Greedy nonzero NLL", (nll[mask] != 0).sum(), mask.sum())
dfout = []
for i, panel in enumerate(panels.to_pylist()):
    x = idx[(pcodes == i) & (~isref)]
    r = gi[x]
    off = 192 if panel == "mtcr" else 200
    assert len(x) % off == 0
    block = x.reshape(-1, off)
    assert np.all(sid[block] == sid[block[:, 0], None])
    assert np.all(dec[block] == dec[block[:, 0], None])
    if panel == "mtcr":
        for split_name in ["fit", "calibration", "test"]:
            selected = block[s.iloc[sid[block[:, 0]]].split.eq(split_name)]
            assert (qid[selected] == qid[selected[0]]).all()
    else:
        assert np.all(qid[block] == qid[block[0]])
    assert len(set(qid[block[0]])) == off
    if panel == "mtcr":
        assert np.all(vals(tr["view"])[block] == np.repeat(np.arange(1, 17), 12))
    base = s.iloc[sid[block[:, 0]]].reset_index()
    base["decoder"] = np.array(decoders.to_pylist())[dec[block[:, 0]]]
    assert not base.duplicated(["student_id", "decoder"]).any()
    ok = valid[x].reshape(-1, off)
    base["n"] = ok.sum(1)
    base["ref_same_q"] = (qid[x] == qid[r]).reshape(-1, off).sum(1)
    base["n_references"] = np.asarray([len(set(row)) for row in r.reshape(-1, off)])

    def mean(a: np.ndarray) -> np.ndarray:
        return np.nanmean(np.where(ok, a.reshape(-1, off), np.nan), axis=1)

    for k in ["base_tokens", "steps", "step_label", "correct", "unicode_chars"]:
        base[k] = mean(vals(tr[k])[x])
    if panel == "original12":
        assert np.array_equal(x, orig_ix)
        base["H_R"] = mean(nll[ref3].mean(1))
        base["n_references"] = 600
    else:
        base["H_R"] = mean(nll[r])
    base["H_S"] = mean(nll[x])
    base["E"] = base.H_R - base.H_S
    if panel == "original12":
        ref_lp = lps[ref3].mean(1)
        diff = lps[x] / nt[x] - (lps[ref3] / nt[ref3]).mean(1)
    else:
        ref_lp = lps[r]
        diff = lps[x] / nt[x] - lps[r] / nt[r]

    if panel == "original12":
        char_diff = lps[x] / n_changed[x, None] - (lps[ref3] / n_changed[ref3, None]).mean(1)
        for j, c in enumerate("QIL"):
            base["char_" + c] = mean(char_diff[:, j])
    for j, c in enumerate("QIL"):
        base["r_" + c] = mean(diff[:, j])
        base["A_" + c] = mean(lps[x, j] - ref_lp[:, j])
        base["K_" + c] = base["A_" + c] - base.E
        base["raw_" + c] = mean(lps[x, j] / nt[x, j])
    base["raw_mean_of_max"] = mean((lps[x] / nt[x]).max(axis=1))
    base["D"] = base[["r_Q", "r_I", "r_L"]].max(axis=1)
    base["lead"] = base[["r_Q", "r_I", "r_L"]].idxmax(axis=1).str[2]
    print(panel, len(x), len(base), "D range", base.D.min(), base.D.max(), flush=True)
    if panel == "mtcr":
        char = vals(tr["unicode_chars"])
        blocks = []
        for unit, arr in [
            ("token", diff),
            ("path", lps[x] - lps[r]),
            ("character", lps[x] / char[x, None] - lps[r] / char[r, None]),
        ]:
            a = arr.reshape(-1, 16, 12, 3).mean(axis=2)
            np.save(w / (unit + ".npy"), a)
        extra = [
            "meta-llama/Llama-3.1-8B-Instruct",
            "Qwen/Qwen2.5-3B-Instruct",
            "Qwen/Qwen2.5-1.5B-Instruct",
        ]
        ixmt = idx[pcodes == i]
        lut = np.full(n, -1, dtype=np.int32)
        lut[ixmt] = np.arange(len(ixmt))
        extra_lps = np.empty((len(ixmt), 3))
        extra_nt = np.empty((len(ixmt), 3), dtype=int)
        for j, c in enumerate(extra):
            sc = pq.read_table(d / "scores.parquet", filters=[("scorer_id", "=", c)])
            ix = ids(sc["trace_id"])
            assert (lut[ix] >= 0).all() and np.all(np.bincount(lut[ix], minlength=len(ixmt)) == 1)
            extra_lps[lut[ix], j] = vals(sc["sum_lp"])
            extra_nt[lut[ix], j] = vals(sc["n_tokens"])
            del sc
        assert (extra_nt > 0).all() and np.isfinite(extra_lps).all()
        print("auxiliary", len(ixmt) * 3, "positive logprob", (extra_lps > 0).sum())
        u, v = lut[x], lut[r]
        for unit, arr in [
            ("token", extra_lps[u] / extra_nt[u] - extra_lps[v] / extra_nt[v]),
            ("path", extra_lps[u] - extra_lps[v]),
            ("character", extra_lps[u] / char[x, None] - extra_lps[v] / char[r, None]),
        ]:
            a = arr.reshape(-1, 16, 12, 3).mean(axis=2)
            np.save(
                w / (unit + "_six.npy"), np.concatenate((np.load(w / (unit + ".npy")), a), axis=2)
            )
    if panel == "original12":
        orig = pd.DataFrame(
            dict(
                student_id=s.index[sid[x]],
                question_id=np.array(questions.to_pylist())[qid[x]],
                decoder=np.array(decoders.to_pylist())[dec[x]],
                trace_id=tr["trace_id"].take(pa.array(x)).to_pylist(),
                valid=valid[x],
                history=s.history.to_numpy()[sid[x]],
                q_score=diff[:, 0],
                i_score=diff[:, 1],
                l_score=diff[:, 2],
                maximum=diff.max(axis=1),
            )
        )
        for j, cc in enumerate("QIL"):
            orig["nt_" + cc] = np.where(np.isfinite(lps[x, j]), nt[x, j], np.nan)
            orig["lp_" + cc] = lps[x, j]
        orig.to_csv(w / "original.csv", index=False)
    if panel == "gsm":
        z = diff.max(axis=1).reshape(-1, 200)
        np.save(w / "responses.npy", z)
        main_rows = base.decoder.eq("T0.6") & ~base.history.eq("Answer")
        assert main_rows.sum() == 4780 and ok[main_rows].all()
        assert np.all(qid[x] == qid[r])
        terms = base.loc[main_rows, ["student_id", "lead", "D"]].copy()
        for j, c in enumerate("QIL"):
            e_term = nll[r] / nt[r, j] - nll[x] / nt[x, j]
            k_term = (lps[x, j] + nll[x]) / nt[x, j] - (lps[r, j] + nll[r]) / nt[r, j]
            assert np.allclose((e_term + k_term)[valid[x]], diff[valid[x], j], atol=1e-12, rtol=0)
            terms["e_" + c] = mean(e_term)[main_rows]
            terms["k_" + c] = mean(k_term)[main_rows]
        for component in ("e", "k"):
            a = terms[[component + "_" + c for c in "QIL"]].to_numpy()
            lead = np.array(["QIL".index(c) for c in terms.lead])
            terms[component + "_win"] = a[np.arange(len(a)), lead]
            terms[component + "_max"] = np.max(a, axis=1)
        assert np.allclose(terms.e_win + terms.k_win, terms.D, rtol=0, atol=1e-12)
        terms.to_csv(w / "token_terms.csv", index=False)
        selected = block[main_rows].ravel()
        paired = gi[selected]
        assert len(selected) == 956000 and len(np.unique(paired)) == 200
        assert np.all(paired.reshape(-1, 200) == paired[:200])
        blp = np.full(n, np.nan)
        for file, expected in [("base_scores", selected), ("ref_base_scores", paired[:200])]:
            records = pq.read_table(d / (file + ".parquet"))
            at = ids(records["trace_id"])
            assert np.array_equal(np.sort(at), np.sort(expected))
            assert pc.all(pc.equal(records["scorer_id"], "qwen2.5-7b")).as_py()
            assert np.array_equal(qid[at], code(records["question_id"], questions))
            tokens = vals(records["n_tokens"])
            assert np.array_equal(tokens, vals(tr["base_tokens"])[at])
            assert (tokens > 0).all() and (vals(records["sum_lp"]) < 0).all()
            blp[at] = vals(records["sum_lp"]) / tokens
        assert np.isfinite(blp[np.r_[selected, paired]]).all()
        tmp = base.loc[main_rows, ["student_id"]].copy()
        lp = blp[selected]
        bp = blp[paired]
        for j, c in enumerate("QIL"):
            tmp["delta_" + c] = (lps[selected, j] / nt[selected, j] - lp).reshape(-1, 200).mean(1)
        tmp["base_mean"] = lp.reshape(-1, 200).mean(1)
        tmp["ref_mean"] = bp.reshape(-1, 200).mean(1)
        tmp["log_shift"] = (lp - bp).reshape(-1, 200).mean(1)
        tmp["ppl_shift"] = (np.exp(-bp) - np.exp(-lp)).reshape(-1, 200).mean(1)
        tmp.to_csv(w / "base_contrasts.csv", index=False)
        del records, blp

    base["reference_condition"] = "verified"
    dfout.append(base)
    if panel == "gsm":
        for cond in ["int8", "prompt", "checkpoint"]:
            sub = base.decoder == "T0.6"
            tmp = base[sub].copy()
            v = block[sub].ravel()
            rt = refs[cond][v]
            assert np.all(rt >= 0)
            a1 = lps[v] / nt[v] - lps[rt] / nt[rt]
            r0 = gi[v]
            print(
                cond,
                "distinct references",
                len(np.unique(rt)),
                "identical teacher scores vs verified",
                (lps[np.unique(rt)] == lps[np.unique(r0)]).all(axis=1).sum(),
                "mean discrepancy",
                abs(lps[rt] / nt[rt] - lps[r0] / nt[r0]).mean(),
                flush=True,
            )
            for j, c in enumerate("QIL"):
                tmp["r_" + c] = a1[:, j].reshape(-1, 200).mean(1)
                tmp["A_" + c] = (lps[v, j] - lps[rt, j]).reshape(-1, 200).mean(1)
                tmp["H_R"] = nll[rt].reshape(-1, 200).mean(1)
                tmp["E"] = tmp.H_R - tmp.H_S
                tmp["K_" + c] = tmp["A_" + c] - tmp.E
            tmp["ref_same_q"] = (qid[v] == qid[rt]).reshape(-1, 200).sum(1)
            tmp["D"] = tmp[["r_Q", "r_I", "r_L"]].max(axis=1)
            tmp["lead"] = tmp[["r_Q", "r_I", "r_L"]].idxmax(axis=1).str[2]
            tmp["reference_condition"] = cond
            dfout.append(tmp)
pd.concat(dfout, ignore_index=True).to_csv(w / "student_derived.csv", index=False)
