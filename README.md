# User segmentation pipeline

This is a governed **batch** segmentation project. It deliberately separates scalable event preparation from small-data modeling: use Delta/Spark for ingestion, data-quality checks, point-in-time feature snapshots, and publishing; use a single-node sklearn job for the per-user clustering population.

## What this is, and what the numbers mean

A reference implementation. **Every row of data in this project is generated**, and it
has no real users: no real customer behaviour, no real revenue, no measured campaign
lift. Nothing here should be read as evidence about anybody's business.

That is a statement about the data, not about the engineering. Deduplication,
point-in-time feature snapshots, schema validation, the transactional publish-and-
withdraw path, the correction horizon, run provenance, and the deployment behaviour on
Databricks are all real and all exercised. What generated data cannot demonstrate is
causal impact, so this project does not claim any.

The distinction is recorded rather than promised. Every run published from this point
records a `validation_kind` of either `synthetic` or `measured` in
`segment_run_manifest`; the job will not accept an approval record without one, the
value is a closed set, and publication itself refuses a run that does not carry a valid
one. `validate_business_outcome` has no default kind, because a default would have to
be one of the two and the wrong guess is the one that claims more. `synthetic` is a
fully supported mode and the normal case here -- not a degraded one, and not a way of
pretending. The `measured` path is implemented and works; it simply has nothing to run
on.

Be precise about what that buys. It makes a label impossible to invent and hard to get
wrong by accident: you cannot mistype a kind, omit one, default into the stronger claim,
or publish without one. It does not stop someone who deliberately generates outcomes and
passes them to the validator as `measured` -- no code can, any more than a spreadsheet
can stop you typing numbers you made up. The guarantee is against accident and
ambiguity, not against a determined author lying about their own project.

## Data scale and runtime

The dev source table holds **1,474,095 generated events from 20,000 users** (2026-08-10 to
2026-09-08). The table is not committed to this repository.

The Databricks job prints its own phase timings. Lowering `bootstrap_runs` (stability
resamples per candidate) from 12 to 6 cut total job time from 1164.8s to 700.6s (40%).

| phase | 12 resamples | 6 resamples | laptop, 6 resamples |
|---|---|---|---|
| Spark snapshot build | 21.1s | 12.8s | — |
| count + `toPandas` | 1.7s | 1.8s | — |
| candidate `fit` | 93.6s | 107.4s | 5.0s |
| `silhouette` | 62.6s | 58.0s | 21.3s |
| **`stability`** | **889.6s** | **468.4s** | 20.7s |
| publication | 19.2s | 12.2s | — |
| **total run** | **1164.8s (19m25s)** | **700.6s (11m41s)** | — |

These are single runs, and run-to-run variance of about 10% has been observed. The shipped
model did not change (KMeans, k=3; 16 of 16 candidates still cleared their gates). The cost is
precision in the reported stability interval: 15 pairs are scored instead of 66.

## Promotion contract

No candidate becomes a campaign-targetable segment merely for having a silhouette score. A candidate must pass silhouette, held-out stability, minimum- and maximum-cluster-share, and baseline gates -- the last rejecting any clustering that merely reproduces a spend-quantile cut. It then requires an approved validation result before registry promotion, recorded with the kind of outcomes it was validated against.

KMeans and GMM compete as genuine challengers: each picks its own k on its own criterion (silhouette for KMeans, BIC for GMM), and the finalists are separated on algorithm-neutral ground. Exactly one champion reaches the serving table -- never two segment IDs per user.

Campaign publication has a second, deliberately separate gate. A Databricks job must
receive a complete approval record: validation ID, outcome metric, approver, approval
date, evidence URI, and the validation kind. Without it, the job may build a feature
snapshot but exits before writing `segment_history`, `segment_run_manifest`, or
`current_segments` -- and it exits by failing the task, so a rejected run alerts rather
than passing quietly. The approval fields are persisted in the run manifest for audit.

## Local setup

```bash
python -m venv .venv
.venv/bin/python -m pip install -e '.[dev,tracking]'
.venv/bin/python -m pytest
```

`SegmentationConfig.as_of_date` is mandatory. This makes each run reproducible against its persisted feature snapshot; `current_date()` is never used for feature creation.

Run a snapshot locally with:

```bash
.venv/bin/python -m user_segmentation.run \
  --events /path/to/events.parquet --as-of-date 2026-09-08 --output ./output
```


## Spark / Delta layer

```bash
.venv/bin/python -m pip install -e '.[dev,tracking,spark]'
JAVA_HOME=/opt/homebrew/opt/openjdk@17 .venv/bin/python -m pytest
```

`user_segmentation.databricks` holds the production path: schema contracts and
`feature_snapshot_id`, the Spark feature builder, bot filtering, Delta publication, and
the job driver. `tests/test_spark_parity.py` asserts the Spark and pandas builders
produce identical snapshots, which is what keeps the two implementations honest.

Publication is two-phase. `segment_history` is append-only and authoritative; a run is
servable only once its `run_id` reaches `segment_run_manifest`; `current_segments` is a
derived materialisation rebuilt idempotently. A run that dies before its commit is
never served.

Deploy with the asset bundle:

```bash
databricks bundle validate -t dev
databricks bundle deploy -t dev
databricks bundle run segmentation_nightly -t dev
```

The nightly schedule ships `PAUSED`; set the `schedule_pause` variable to `UNPAUSED`
when the workspace and tables exist.

Before enabling publication, add these six task parameters from an approved outcome
record: `--business-validation-id`, `--business-outcome-metric`,
`--business-approved-by`, `--business-approved-at YYYY-MM-DD`,
`--business-evidence-uri`, and `--validation-kind {synthetic,measured}`. The job
refuses partial records, and `--validation-kind` is inside that group rather than
beside it: an approval that does not say what it was validated against is incomplete,
not merely unlabelled.

Public outcome CSVs must pass `user_segmentation.csv_safety.load_outcomes_csv` before
validation. It accepts only the exact `user_id,outcome_value,outcome_date` schema,
enforces size/row limits and ISO dates, and rejects spreadsheet-formula prefixes and
unrecognised columns. Treat all downloaded cell text as data, never instructions.

`synthetic_future_outcomes(assignments, as_of_date)` creates a deterministic
CSV-shaped future-outcome frame, and `validate_synthetic_demo` runs the approval
workflow on it. Draws are keyed on a hash of `user_id` rather than row position, so the
same users give the same outcomes whatever order Spark hands them over in.

Read what it approves with care. The generated outcome is a function of `segment_label`
and nothing else, so the validation approves **by construction** -- the reported lift
measures that the generator used the labels, and nothing about behaviour. That is why
`validate_synthetic_demo` declares its kind rather than accepting one, so nothing routed
through *it* can come out labelled `measured`. `synthetic_future_outcomes` is still a
public function whose frame can be handed to the generic validator directly; that path
is the deliberate-misuse case above, not an accident the type system can catch.

Each scheduled job also reprocesses completed dates in a seven-day correction horizon,
then publishes its scheduled date. This admits late events without allowing a historical
backfill to replace the latest serving cohort. Change the horizon with
`--correction-horizon-days`; dates outside it require an explicit manual backfill.
