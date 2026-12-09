# User segmentation pipeline

This is a governed **batch** segmentation project. It deliberately separates scalable event preparation from small-data modeling: use Delta/Spark for ingestion, data-quality checks, point-in-time feature snapshots, and publishing; use a single-node sklearn job for the per-user clustering population.

## What this is, and what the numbers mean

The pipeline runs on two data sets, and they support different claims:

- **Clickstream (generated).** The original web-events feature set. Every row is
  generated: no real users, no real revenue, no measured campaign lift.
- **Online Retail II (real).** About 1.07 million real invoice lines from a UK online
  retailer, 2009 to 2011, segmented with a retail feature set and validated against what
  those customers actually did next. See [Real data: Online Retail II](#real-data-online-retail-ii).

Neither supports a causal claim: the validation is observational, so nothing here
measures campaign lift or revenue impact.

For the generated clickstream data, that is a statement about the data, not about the
engineering. Deduplication,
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
fully supported mode and the normal case for the clickstream data -- not a degraded one,
and not a way of pretending. The `measured` path runs on the Online Retail II data below.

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

## Real data: Online Retail II

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) holds every
invoice line from a UK online gift retailer between 2009-12-01 and 2011-12-09. It has no
sessions or clicks, so it has its own feature set (`retail.py`, version 1.0.0) instead of
being forced into the clickstream one. Model selection, gates and publication are shared.

![Cleaning, segmenting and validating Online Retail II in the terminal](docs/demo/retail-demo.gif)

```bash
.venv/bin/python -m pip install -e '.[retail]'
segmentation-retail fetch --zip online_retail_ii.zip --out data/online_retail_ii
segmentation-retail run --clean data/online_retail_ii/clean.parquet --as-of-date 2011-08-31 --output retail-run
```

**Cleaning.** Each rule sees only what the previous one kept, and every drop is counted in
`clean_audit.json`:

| step | rows |
|---|---:|
| raw invoice lines | 1,067,371 |
| exact duplicate lines | -34,335 |
| no customer id | -235,151 |
| cancellations (invoice `C...`) | -18,390 |
| non-product lines (postage, fees, adjustments, vouchers) | -2,856 |
| non-positive quantity or price | -60 |
| **kept** | **776,579 lines, 5,852 customers** |

**Features.** One row per customer who bought in the 365 days up to `as_of_date`:
recency, invoice count, spend (GBP), average basket, distinct products, and tenure (from
the first purchase at any earlier date). Nothing after `as_of_date` is read. The Spark
builder is held to the pandas one by `tests/test_retail_spark_parity.py`.

**Result, as of 2011-08-31.** 4,324 customers. 7 of 16 candidates cleared the statistical
gates, and KMeans with k=3 won (silhouette 0.32, held-out stability ARI 0.75, agreement
with a plain spend cut 0.37):

| segment | customers | median spend (GBP) | median invoices | median recency (days) | median tenure (days) | bought again within 90 days |
|---|---:|---:|---:|---:|---:|---:|
| High-spend / Active | 1,538 | 2,097 | 6 | 37 | 548 | 76.5% |
| Mid-spend / Active | 433 | 355 | 1 | 36 | 64 | 50.6% |
| Mid-spend / Dormant | 2,353 | 368 | 1 | 234 | 381 | 31.7% |

**Measured validation.** The outcome is whether each customer bought again between
2011-09-01 and 2011-11-29, taken from the same data after the cutoff. Coverage was 100%.
Repurchase rates differ by 44.7 points between segments (lower bound 41.3 after the
multiple-comparison correction). Adding segments to spend tiers lifts the 5-fold AUC from
0.716 to 0.742 (lift 0.026, lower bound 0.017), so the segments carry information spend
alone does not. Both gates passed, so `validation_kind` is `measured`. This is
observational: it shows the segments separate future behaviour, not that targeting them
causes anything.

The local run takes about 35 seconds on a laptop (fit 6s, stability 23s, silhouette 3s).
On Databricks, `resources/retail_job.yml` loads the parquet into
`silver_retail_transactions` and publishes to separate `retail_*` tables, gated on the
same sign-off as the clickstream job. The first serverless run (2026-12-08, code
`338d499`) loaded 776,579 rows, built the same 4,324-customer snapshot as the local run,
and published in 87s of task time (stability resampling 48s); the whole job, including
serverless start-up, took about 3 minutes. Its approval record cites
`docs/evidence/retail-2011-08-31-validation.json`. In retail tables, `high_value_threshold_usd` holds
GBP; the column keeps its name so the shared publication schema does not fork.

Data: Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D. Licensed CC BY 4.0. The data is not committed here.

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
