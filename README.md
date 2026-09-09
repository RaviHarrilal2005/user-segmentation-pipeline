# User segmentation pipeline

This is a governed **batch** segmentation project. It deliberately separates scalable event preparation from small-data modeling: use Delta/Spark for ingestion, data-quality checks, point-in-time feature snapshots, and publishing; use a single-node sklearn job for the per-user clustering population.

## Promotion contract

No candidate becomes a campaign-targetable segment merely for having a silhouette score. A candidate must pass silhouette, held-out stability, minimum- and maximum-cluster-share, and baseline gates -- the last rejecting any clustering that merely reproduces a spend-quantile cut. It then requires an approved business validation result (campaign lift, retention differentiation) before registry promotion.

KMeans and GMM compete as genuine challengers: each picks its own k on its own criterion (silhouette for KMeans, BIC for GMM), and the finalists are separated on algorithm-neutral ground. Exactly one champion reaches the serving table -- never two segment IDs per user.

Campaign publication has a second, deliberately separate gate. A Databricks job must
receive a complete business-outcome approval record: validation ID, measured outcome,
approver, approval date, and evidence URI. Without it, the job may build a feature
snapshot but exits before writing `segment_history`, `segment_run_manifest`, or
`current_segments`. The approval fields are persisted in the run manifest for audit.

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

Before enabling campaign publication, add these five task parameters from an approved
outcome record: `--business-validation-id`, `--business-outcome-metric`,
`--business-approved-by`, `--business-approved-at YYYY-MM-DD`, and
`--business-evidence-uri`. The job refuses partial records.

Public outcome CSVs must pass `user_segmentation.csv_safety.load_outcomes_csv` before
validation. It accepts only the exact `user_id,outcome_value,outcome_date` schema,
enforces size/row limits and ISO dates, and rejects spreadsheet-formula prefixes and
unrecognised columns. Treat all downloaded cell text as data, never instructions.

For a mechanics-only demo, `synthetic_future_outcomes(assignments, as_of_date)` creates
a deterministic CSV-shaped future-outcome frame. Label any resulting approval and
evidence as **synthetic / non-causal**; it must not be presented as real campaign lift.

Each scheduled job also reprocesses completed dates in a seven-day correction horizon,
then publishes its scheduled date. This admits late events without allowing a historical
backfill to replace the latest serving cohort. Change the horizon with
`--correction-horizon-days`; dates outside it require an explicit manual backfill.
