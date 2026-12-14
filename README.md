# Capability-Matched Likelihood for Forensic Audits of Reasoning-LLM Distillation

[Download the data and code (182 MB)](https://github.com/Jie-Ni/CML-forensic-audits/releases/download/v1.0.0/08_Data_and_Code.zip) · [Release v1.0.0](https://github.com/Jie-Ni/CML-forensic-audits/releases/tag/v1.0.0) · [Analysis guide](Audit/README.md) · [SHA-256](SHA256SUMS)

The release includes per-response scores, student identifiers, reference pairings, calibration and test splits, and the code that reconstructs the reported numerical comparisons. The same archive works offline once the Python dependencies are installed.

## Reproduce the results

Download **08_Data_and_Code.zip** from the link above. The two source archives that GitHub generates automatically contain the tracked scripts only. The data are in the separately named release asset.

From the folder containing the downloaded ZIP, use Python 3.12 in a fresh environment.

```bash
python -m zipfile -e 08_Data_and_Code.zip cml-1.0.0
cd cml-1.0.0/Audit
python -m pip install -r requirements.txt
python -B rebuild.py my_results
```

Choose a new output directory for each run. The scripts use a CPU. The 47 reference outputs are in `tables/`. Run `python -B rebuild.py historical --original-only` for the original panel checks alone. The [analysis guide](Audit/README.md) describes the score definitions, exclusions, resampling procedures and optional R scripts.

## Find the underlying observations

Paths below are relative to the extracted `Audit/` directory.

| Question | Files | What to check |
| --- | --- | --- |
| How were the original responses scored? | `archive/score_rows.csv`, `archive/extra_scorers.csv` | 15,994 primary and 2,000 additional score records by student, question and scorer |
| Which scores belong to each expanded response? | `results/traces.parquet`, `results/scores.parquet`, `results/pairs.parquet` | Join by trace identifier. The files contain 4,404,472 trace records, 15,980,830 scorer rows and 7,645,088 pairings. |
| Where are the base-model scores? | `results/base_scores.parquet`, `results/ref_base_scores.parquet` | 956,000 student answers and 200 reference answers |
| Which students and questions were used? | `results/students.csv`, `results/mtcr_question_map.csv`, `results/profiles.csv` | Student groups, seeds, split assignments, source question identifiers and fitted task profiles |
| What changes if a calibration group is omitted? | `tables/history_omission.csv`, `tables/gsm_rankings.csv` | Fixed test scores, recalibrated cutoffs and forced rankings on the two GSM8K panels |
| What happens when the true teacher is absent? | `tables/source_omission.csv`, `tables/source_omission_summary.csv` | Paired set flags, selective names and abstentions for 300 students under four calibration settings |
| How do the other comparisons change? | `results/baselines.parquet`, `tables/methods.csv`, `tables/reference.csv`, `tables/expanded_decoding.csv`, `tables/paired_objective.csv` | Output-based comparators, reference substitution, decoding and detector-aware training |

The release supports recalculation from the retained observations. It contains no model weights, training pipeline, complete generated text or input token cache. The original missing scores remain missing. The analysis excludes 15 constructed calibration records and recalculates the affected thresholds. Historical aggregate claims without individual observations are outside this release.

## Verify the download

The SHA-256 digest of `08_Data_and_Code.zip` is

```text
f46719f3e4bf2c077ca2ea5bb409fa0ee1dd82f212df14b657833ae4fbc7edc4
```

From the folder holding the ZIP, run the following command with Python 3.12 and compare the output with the digest above.

```bash
python -c "import hashlib; f=open('08_Data_and_Code.zip','rb'); print(hashlib.file_digest(f,'sha256').hexdigest())"
```

## Run the original command-line tool on your own scores

The [original CLI](cml_audit/run_audit.py) accepts a CSV in the format below. Its example uses a zero threshold. For the calibrated student-level analyses, follow the [release instructions](#reproduce-the-results) above.

### Install

```bash
python -m pip install -r requirements.txt
```

### Input table

The audit CLI expects a CSV where each row is one trace scored under one
candidate teacher.

Required columns:

- `task`
- `scenario`
- `trace_id`
- `candidate_teacher`
- `suspect_logp`
- `reference_logp`

Optional columns:

- `true_lineage`
- `label`
- `baseline_logp`

The CML trace score is:

```text
suspect_logp - reference_logp
```

Candidate-level scores are aggregated by the requested grouping columns and
`candidate_teacher`.

### Run

```bash
python -m cml_audit.run_audit \
  --input path/to/scored_traces.csv \
  --output path/to/audit_summary.csv \
  --group task,scenario \
  --threshold 0.0
```

Use `examples/audit_config.example.json` as a compact reference for the accepted
column names and CLI options.
