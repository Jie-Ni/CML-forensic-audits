# Capability-Matched Likelihood for Forensic Audits of Reasoning-LLM Distillation

Keep `data.zip` compressed beside `rebuild.py`. Use Python 3.12.

```bash
python -m pip install -r requirements.txt
python -B rebuild.py
```

The CPU run writes 52 CSV tables to `rebuilt/`. Use `--out DIR` for another empty directory. No model or network access is needed after installation.

## Inputs

- `results/` and `expanded/` contain student assignments, response features and per-trace scores. Join by `trace_id`. `pairs.parquet` links student and reference traces.
- `models.csv`, `questions.csv` and `compute.csv` describe the models, prompts and training costs. `mpt.parquet` stores first-token bytes and `phylo.parquet` stores prefix draws.
- `multiview/` contains the question split, trace index, scores, fitted profiles and candidate decisions. The export clipped mean log scores to [−2.90, −0.028]. The script repeats the comparison with the two uncapped totals in `uncapped.csv`.

The MATH panel has ten training seeds per source. In `detection.csv`, MATH intervals resample whole students within each source and refit the response cutoff in each of 10,000 draws (seed 27765). `student_signs.csv` reports student counts at zero. Join student IDs within each panel.

Each score covers `n_tokens` visible tokens starting at `assistant_start`. Divide `sum_lp` by `n_tokens` for nats per token. Full answers are excluded.

The closed-list leader is a ranking. Naming also requires calibration against rival sources.
