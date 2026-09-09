# Next-session handoff — User Segmentation Pipeline

Last updated: 2026-09-09

## Current state

The project is a deliberately right-sized batch segmentation reference, not a distributed ML demo. Delta/Spark is intended for governed event ingestion and feature snapshots; sklearn is intended for the roughly 100k-row per-user modeling population.

- Tests: the non-Spark suite passes (`17 passed`), as do the correction-horizon
  Spark integration tests (`5 passed`) and the new Delta serving-date regression
  (`2 passed`). Spark needs unsandboxed local socket access to start Py4J.
- Lint: `ruff check .` passes.
- Python environment: the `.venv` beside the project directory.
- Project root: this repository.
- The original initial implementation is backed up at `/tmp/seg/codex_original/` (temporary location; do not rely on it persisting).

Run verification (the Spark tests need `JAVA_HOME`; Homebrew's openjdk@17 is not on PATH):

```bash
JAVA_HOME="$(brew --prefix openjdk@17)" ../.venv/bin/python -m pytest -q
../.venv/bin/python -m ruff check .
```

Local toolchain added this session: `openjdk@17` (Homebrew formula, no sudo), `pyspark==3.5.3`,
`delta-spark==3.2.1`, and `setuptools<82` for the `distutils` shim pyspark 3.5 still imports
on Python 3.13.

## What is implemented

- Point-in-time feature creation with required input schema, event deduplication, purchase-only spend, empty-window schema preservation, and calendar-day recency.
- Explicit `as_of_date`; feature creation never calls `current_date()`.
- Signed `log1p` transformation followed by scaling, so chargebacks are not silently converted to zero spend.
- KMeans and GMM candidate evaluation for configured `k` values.
- Silhouette, stability ARI, BIC/inertia, cluster-size, and spend-quantile-baseline diagnostics.
- One selected model/cluster ID only in serving output; no unresolved KMeans/GMM dual IDs.
- Population-quantile profile labels with a mapping version.
- Snapshot publication with duplicate/empty rejection, append-only local history, and atomic individual Parquet replacements.
- A configurable seven-day correction horizon that reprocesses completed historical
  dates and preserves the newest `as_of_date` in serving.
- Optional MLflow logging adapter and a local CLI entry point.

## Resolved since the last handoff

1. **Publication is now transactional.** `segment_history` is append-only and authoritative;
   a run is servable only once its `run_id` reaches `segment_run_manifest`, and that append is
   the commit point; `current_segments` is a derived materialisation rebuilt idempotently.
   A crash before the commit leaves orphan history rows that are never served; a crash after it
   is repaired by re-running `rebuild_current`. Both crash points and the concurrent-append race
   are covered by tests in `tests/test_publish_delta.py` and mirrored in `tests/test_publish.py`.
2. **GMM selection is algorithm-coherent.** Each algorithm picks its own k on its own criterion
   (KMeans on silhouette, GMM on BIC), then the two finalists are separated on algorithm-neutral
   ground (stability, then distance from the baseline rule). Ranking everything by silhouette
   handed the championship to KMeans by construction.
3. **Stability is named honestly** — repeated subsampling with common-held-out scoring, ~25% of
   rows scored per pair. Confidence intervals are still not reported.
4. **Run provenance is bound into the manifest.** A Delta version alone is meaningless
   without its table, so `segment_run_manifest` now carries source table identity, input
   Delta version, event-schema and feature versions, lookback, canonical feature columns,
   bot-filter version with excluded event/user counts, code version (git sha + dirty flag),
   a config digest, and an artifact URI. `run_id` is enforced as an idempotency key, so a
   retry is safe to issue and a committed run cannot be silently republished.
5. **Bot-filter exclusions are recorded**, so changing the rule can no longer introduce
   invisible selection bias.
6. **Databricks integration is built and tested locally.** `user_segmentation.databricks` holds
   schema contracts and `feature_snapshot_id`, the Spark feature builder, bot filtering, Delta
   publication, and the job driver. `databricks.yml` + `resources/segmentation_job.yml` define the
   asset bundle. The authenticated dev bundle now validates against the real workspace; it has not
   yet been deployed or run there.

## Important unresolved issues

1. **No business-outcome gate.** The spend-quantile ARI gate is a smoke alarm; an uneven monotonic
   spend partition can evade it. Held-out campaign lift, conversion/retention differentiation, or
   incremental predictive value against an explicit spend-tier baseline is still required before
   any campaign-facing output.
2. **Feature policy requires product ownership.** Decide whether `total_spend_usd` means net
   revenue (including refunds) or gross purchases plus an explicit refund feature. The signed
   transform preserves negative values but does not resolve the semantic choice.
3. **Late-arrival correction is deliberately broad.** The job now recomputes every previously
   completed `as_of_date` in a seven-day correction horizon, oldest first, then processes the
   scheduled date. That creates new immutable snapshots and keeps `current_segments` pinned to the
   newest `as_of_date`, even when a historical correction publishes last. Silver has no trustworthy
   arrival timestamp, so it cannot yet target only changed dates/users; outside the horizon, an
   operator must request a manual backfill.
4. **Production operation is untested.** The dev workspace/catalog/schema and auth profile are now
   configured, but the bundle has not been deployed and no Databricks job has run. MLflow registry
   configuration is likewise untested. Do not claim deployment readiness.
5. **Stability confidence intervals** are not reported, only a point estimate.
6. **Concurrency is tested in one JVM, not across jobs.** The append race uses threads on a
   shared Spark session, which exercises this code's behaviour rather than Delta's under
   genuinely independent drivers. `max_concurrent_runs: 1` in the job definition is what
   actually prevents concurrent runs today.

## Databricks tooling already installed

- CLI: `databricks` version `1.15.0`.
- Local read-only MCP server: `databricks-mcp-server/server.py`, alongside this repository.
- Registered in Codex and Claude Desktop configuration; restart those clients to load it.
- Authenticated workspace: `DEFAULT` is configured for
  `https://dbc-e8cc64c5-d928.cloud.databricks.com`.
- Verified dev target: `workspace.segmentation_dev` (the previously configured
  `main` catalog does not exist). The schema is owned by the authenticated user and
  contains Delta `silver_events` and `feature_snapshots` tables. `silver_events` has
  1,474,095 rows / 19,870 users dated 2026-08-10 through 2026-09-08, comfortably
  inside the driver population boundary for a 2026-09-09 run.
- `databricks bundle validate -t dev` passes after setting the dev catalog override
  to `workspace`. Deployment has not been attempted; review the serverless compute
  choice before starting a job.

The MCP server intentionally exposes only version/profile status, job discovery, and Unity Catalog discovery. It does not allow arbitrary shell commands, writes, job runs, grants, or secrets operations.

## Suggested first resumed work

1. Deploy the validated bundle to `dev`, then run and observe the first job.
2. Add the business-validation gate before enabling any campaign-facing output.
3. Resolve net-vs-gross revenue semantics with the product owner.
4. Add a reliable Silver arrival timestamp if targeted late-event corrections are needed; otherwise
   retain the seven-day broad recomputation policy.
5. Wire MLflow experiment/registry configuration once workspace details exist.

## Useful files

- `README.md` — local setup and pipeline scope.
- `docs/DESIGN.md` — revised design decisions.
- `src/user_segmentation/features.py` — feature-snapshot contract.
- `src/user_segmentation/modeling.py` — evaluation, gates, labels, and known statistical choices.
- `src/user_segmentation/publish.py` — local single-writer publication reference.
- `src/user_segmentation/databricks/` — Spark feature builder, Delta publication, job driver, schema.
- `databricks.yml`, `resources/segmentation_job.yml` — asset bundle and nightly job.
- `tests/test_spark_parity.py` — asserts the Spark and pandas builders agree; the guard against
  silent drift between the two implementations of one feature contract.
- `tests/` — regression tests added during adversarial review.
