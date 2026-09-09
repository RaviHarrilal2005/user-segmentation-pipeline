# Next-session handoff — User Segmentation Pipeline

Last updated: 2026-09-09

A deliberately right-sized batch segmentation reference, not a distributed ML demo. Delta/Spark
does governed event ingestion and feature snapshots; sklearn does the ~100k-row per-user
modelling population on a single node.

## Start here

```bash
cd ~/Projects/user-segmentation-pipeline
JAVA_HOME="$(brew --prefix openjdk@17)" ../.venv/bin/python -m pytest -q   # 80 passed
../.venv/bin/python -m ruff check .                                        # clean
```

- Python environment: the `.venv` **beside** the project directory, not inside it.
- Spark tests need `JAVA_HOME` (Homebrew's openjdk@17 is not on PATH) and unsandboxed local
  socket access to start Py4J.
- Git: `main` at `9da7fea`, pushed to `origin`
  (`github.com/RaviHarrilal2005/user-segmentation-pipeline`, private). Working tree clean.
- Local toolchain installed previously: `openjdk@17` (Homebrew, no sudo), `pyspark==3.5.3`,
  `delta-spark==3.2.1`, `setuptools<82` for the `distutils` shim pyspark 3.5 still imports on
  Python 3.13.

## Live workspace state

This is the part that goes stale fastest. Verify before trusting it.

| | |
|---|---|
| Host | `https://dbc-e8cc64c5-d928.cloud.databricks.com` (CLI profile `DEFAULT`, OAuth) |
| Catalog / schema | `workspace.segmentation_dev` — `main` does not exist on this workspace |
| Job | `1046134517902422`, `[dev rharrilal2023] [dev] user segmentation`, schedule **PAUSED** |
| Compute | Serverless only. Classic job clusters are rejected outright. |
| Source table | `silver_events`: 1,474,095 synthetic events, 20,000 users, 2026-08-10 → 2026-09-08 |
| Serving now | `9e26b2f8-97fb-4f46-a86b-b283d23e144a`, as_of 2026-09-09, 19,814 users |
| Manifest | 7 runs: 4 complete, 3 withdrawn |
| Deployed wheel | built from `45e49b1` (+ the `bootstrap_runs=6` edit). **`main` is ahead.** |

Bundle variables for this workspace live in `.databricks/bundle/dev/variable-overrides.json`,
which is gitignored so no workspace-specific catalog or personal address is committed. Losing
that file is why a fresh clone fails `bundle validate`; recreate it with `catalog: workspace`,
`schema: segmentation_dev`, and an `alert_email`.

Three of the seven runs are withdrawn runtime probes. They exist because measuring the job
required publishing, and publication is the last step. Withdraw any probe you publish — see the
runbook — rather than leaving it in serving.

## Running it

The job **refuses to publish without a business-outcome approval record**, so a bare run exits 2
by design. A manual run needs the full parameter list:

```bash
databricks bundle deploy -t dev
databricks api post /api/2.2/jobs/run-now --json '{
  "job_id": 1046134517902422,
  "python_params": [
    "--events","workspace.segmentation_dev.silver_events",
    "--feature-snapshots","workspace.segmentation_dev.feature_snapshots",
    "--history","workspace.segmentation_dev.segment_history",
    "--manifest","workspace.segmentation_dev.segment_run_manifest",
    "--current","workspace.segmentation_dev.current_segments",
    "--as-of-date","2026-09-13",
    "--business-validation-id","...","--business-outcome-metric","...",
    "--business-approved-by","...","--business-approved-at","2026-09-09",
    "--business-evidence-uri","..."]}'
```

Prefer `jobs/run-now` over `bundle run`: `bundle run` cancels the run if the CLI process dies,
which has happened here. To take a run out of serving:

```
segmentation-withdraw --history ... --manifest ... --current ... \
  --run-id <run_id> --reason "why"
```

submitted as a one-off `jobs/runs/submit` wheel task against the deployed wheel.

The source table is synthetic and is not in the repo. It holds four behavioural archetypes chosen
so the clusters are *not* a spend ordering, which is what lets a run clear `max_baseline_ari` on
structure the spend-quantile rule cannot reproduce.

## What is implemented

- Point-in-time feature creation with early Silver schema/type validation, event deduplication,
  purchase-only spend, empty-window schema preservation, and calendar-day recency.
- Explicit `as_of_date`; feature creation never reads the wall clock.
- Signed `log1p` then scaling, so chargebacks are not silently mapped to zero spend.
- KMeans and GMM evaluated on equal terms: each picks its own k on its own criterion (KMeans on
  silhouette, GMM on BIC), then the finalists meet on algorithm-neutral ground.
- Silhouette, stability ARI with a reported spread, BIC/inertia, cluster-size, and
  spend-quantile-baseline diagnostics.
- Population-quantile profile labels with a mapping version, plus an explicit high-value tail flag.
- Transactional publication: append-only history, a manifest append as the commit point, a
  derived `current_segments`, and an append-only withdrawal path.
- A seven-day correction horizon that reprocesses only historical dates whose event window
  actually changed.
- Offline business-outcome validation against a spend-tier baseline, gated on approval provenance.
- Optional MLflow logging adapter, a local CLI, and a Databricks asset bundle.

## Open issues

1. **No real business-outcome evidence.** The code now *requires* an approval record before it
   will publish, and `business_validation.py` implements offline criteria against a spend-tier
   baseline. What does not exist is a measured outcome to approve against. On the 120-user fixture
   in `tests/test_business_validation.py` it approves with a 38.3-point outcome-rate spread
   (22.3-point lower bound after correcting for having searched the segments for extremes) and a
   0.297 AUC lift whose paired lower bound is 0.049. Read that lift with care: the spend baseline
   scores 0.354 there, below chance, because spend is independent of the outcome by construction.
   The fixture validates mechanics, not causal impact.
2. **Feature policy needs a product owner.** Is `total_spend_usd` net revenue including refunds,
   or gross purchases plus an explicit refund feature? The signed transform preserves negative
   values but does not resolve the semantics.
3. **Only `dev` has run, and only by hand.** The `prod` target, its service principal, the
   `UNPAUSED` schedule, and MLflow experiment/registry wiring are all untested. Every run used
   explicit `--python-params`; the scheduled `{{job.trigger.time.iso_date}}` substitution has
   never fired. Compute is Free-Edition serverless, so paid-workspace behaviour is unobserved.
4. **The correction horizon is not a complete dependency detector.** It compares each candidate
   date's raw event-window multiset between the Delta version its last complete run observed and
   the current one, skipping byte-identical windows, and corrects conservatively when an old
   version has been vacuumed. But it treats rows outside the timestamp window as irrelevant, and
   bot filtering is session-global — so a late event outside a window but in a session inside it
   can change bot classification undetected. Add reliable arrival semantics, or make bot filtering
   window-local, before claiming otherwise.
5. **Concurrency is tested in one JVM, not across jobs.** The append race uses threads on a shared
   Spark session, which exercises this code rather than Delta under genuinely independent drivers.
   `max_concurrent_runs: 1` is what actually prevents concurrent runs today.
6. **Runtime margin is thin and environment-specific.** 11m41s against a 15-minute budget, with
   ~10% run-to-run variance observed. See the runtime note below before changing the candidate
   grid, the population, or `bootstrap_runs`.

## Runtime: measured, not estimated

Phase timings come from the job itself (`MODEL_EVALUATED ... fit_s= silhouette_s= stability_s=`).

| phase | 12 resamples | 6 resamples | laptop, 6 resamples |
|---|---|---|---|
| Spark snapshot build | 21.1s | 12.8s | — |
| count + `toPandas` | 1.7s | 1.8s | — |
| candidate `fit` | 93.6s | 107.4s | 5.0s |
| `silhouette` | 62.6s | 58.0s | 21.3s |
| **`stability`** | **889.6s** | **468.4s** | 20.7s |
| publication | 19.2s | 12.2s | — |
| **total run** | **1164.8s (19m25s)** | **700.6s (11m41s)** | — |

This was never a pipeline efficiency problem — Spark and publication together are 25s. Stability
resampling was 76% of the run. It is not thread starvation either: locally the stability phase
takes the same time at one thread as at ten. The driver runs many small fits about twenty times
slower than a laptop while the vectorised silhouette is only about three times slower, and the
whole grid finishes in about 47s locally.

Lowering `bootstrap_runs` from 12 to 6 closed the gap. The shipped model is unchanged (KMeans k=3,
16/16 candidates still clearing their gates) and the k=10 KMeans stability estimate moves 0.9425
to 0.9057 against a 0.60 gate. The cost lands on the reported interval: 15 pairs are scored
instead of 66, so `stability_ari_spread_low/high` now sits close to the plain range of those pair
scores. Raise `bootstrap_runs` if the interval needs to mean more.

**Do not buy runtime from the fitting budget.** Lowering `n_init` only for the resamples makes
stability measure a different estimator than the one that ships, and it penalises KMeans far more
than GMM — which biases the very tiebreak the two finalists are separated on. That was tried and
removed. A larger driver removes the constraint entirely at no statistical cost.

## Where to pick up

1. **Get a real approval record.** Define and measure the business outcome, run
   `validate_business_outcome` against it, and pass the resulting five parameters. Until then the
   job can only publish probes, and probes should be withdrawn.
2. **Resolve net-vs-gross revenue semantics** with the product owner (open issue 2).
3. **Redeploy and exercise the scheduled path.** `main` is ahead of the deployed wheel. Deploy,
   then let the schedule fire once with `{{job.trigger.time.iso_date}}` before trusting it.
4. **Wire MLflow** experiment and registry configuration; the workspace now exists.
5. **Add a Silver arrival timestamp** if targeted late-event correction is wanted; otherwise keep
   the current window-comparison policy and its known blind spot.

## Useful files

- `src/user_segmentation/features.py` — the feature-snapshot contract.
- `src/user_segmentation/modeling.py` — evaluation, gates, labels, and the statistical choices.
- `src/user_segmentation/business_validation.py` — the outcome gate and its criteria.
- `src/user_segmentation/publish.py` — local single-writer publication reference.
- `src/user_segmentation/databricks/delta_io.py` — the one place deciding whether a Delta
  reference is a Unity Catalog name or a path.
- `src/user_segmentation/databricks/publish_delta.py` — governed publication and withdrawal.
- `src/user_segmentation/databricks/job.py` — job driver, correction horizon, phase timing.
- `_build/backend.py` — PEP 517 wrapper stamping the build sha into the wheel.
- `databricks.yml`, `resources/segmentation_job.yml` — asset bundle and nightly job.
- `tests/test_spark_parity.py` — asserts the Spark and pandas builders agree; the guard against
  silent drift between two implementations of one feature contract.
- `docs/DESIGN.md` — design decisions and their reasoning.

## Working notes

- A Codex CLI session edits and commits this same working tree concurrently. Run `git status`
  and `git log` before starting and before committing; do not assume uncommitted work is yours.
- Several defects here were found by reading diffs, not by failing tests — a passing suite is not
  evidence that a statistical change is sound. When a change claims a cost saving, measure it on
  the target environment: a laptop measurement of the stability budget was wrong by two orders of
  magnitude relative to the serverless driver.
