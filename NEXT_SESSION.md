# Next-session handoff — User Segmentation Pipeline

Last updated: 2026-09-08

## Current state

The project is a deliberately right-sized batch segmentation reference, not a distributed ML demo. Delta/Spark is intended for governed event ingestion and feature snapshots; sklearn is intended for the roughly 100k-row per-user modeling population.

- Tests: `16 passed` as of this handoff.
- Lint: `ruff check .` passes.
- Python environment: `/Users/raviharrilal/Projects/.venv`.
- Project root: `/Users/raviharrilal/Projects/user-segmentation-pipeline`.
- The original initial implementation is backed up at `/tmp/seg/codex_original/` (temporary location; do not rely on it persisting).

Run verification:

```bash
/Users/raviharrilal/Projects/.venv/bin/python -m pytest -q
/Users/raviharrilal/Projects/.venv/bin/python -m ruff check .
```

## What is implemented

- Point-in-time feature creation with required input schema, event deduplication, purchase-only spend, empty-window schema preservation, and calendar-day recency.
- Explicit `as_of_date`; feature creation never calls `current_date()`.
- Signed `log1p` transformation followed by scaling, so chargebacks are not silently converted to zero spend.
- KMeans and GMM candidate evaluation for configured `k` values.
- Silhouette, stability ARI, BIC/inertia, cluster-size, and spend-quantile-baseline diagnostics.
- One selected model/cluster ID only in serving output; no unresolved KMeans/GMM dual IDs.
- Population-quantile profile labels with a mapping version.
- Snapshot publication with duplicate/empty rejection, append-only local history, and atomic individual Parquet replacements.
- Optional MLflow logging adapter and a local CLI entry point.

## Important unresolved issues

1. **Publication is not transactionally atomic across history and current.** Each local Parquet file uses atomic replacement, but a crash between history replacement and current replacement can leave an inconsistent pair. Concurrent local writers can also lose an append during read-concatenate-replace. Production must use Delta tables plus a single atomic run manifest/current-pointer transaction, with one scheduled writer.

2. **GMM selection semantics are incomplete.** GMM now passes the same basic gates as KMeans, but the global champion sort is stability then silhouette. GMM BIC is recorded but not part of selection. Decide one of:
   - Make GMM diagnostic/challenger-only and remove it from champion selection; or
   - Define an algorithm-specific, pre-registered selection rule (including BIC) and compare business validation results, not raw BIC against KMeans inertia.

3. **The spend-quantile ARI gate is a smoke test, not proof of behavioral value.** Uneven monotonic spend partitions can evade it. Require a real business gate such as held-out campaign lift, conversion/retention differentiation, or incremental predictive value versus an explicit spend-tier baseline.

4. **Stability naming and methodology need correction.** `_stability_ari` independently draws half-samples. The training samples overlap by about 25%; only the common held-out rows (about 25%) are scored. Call it repeated subsampling/common-held-out ARI, not “disjoint half-samples” or “full held-out stability.” Decide whether this is sufficient at production scale and document confidence intervals.

5. **Feature policy requires product ownership.** Decide whether `total_spend_usd` means net revenue (including refunds) or gross purchases plus an explicit refund feature. Signed transform preserves negative values but does not resolve that semantic choice.

6. **Databricks integration is not built.** No workspace, catalog/schema/table paths, authentication profile, or Delta test environment has been provided. Do not claim deployment readiness.

## Databricks tooling already installed

- CLI: `databricks` version `1.15.0`.
- Local read-only MCP server: `/Users/raviharrilal/Projects/databricks-mcp-server/server.py`.
- Registered in Codex and Claude Desktop configuration; restart those clients to load it.
- It has no authenticated workspace yet. Ravi must run:

```bash
databricks auth login --profile DEFAULT --host https://YOUR-WORKSPACE.cloud.databricks.com
```

The MCP server intentionally exposes only version/profile status, job discovery, and Unity Catalog discovery. It does not allow arbitrary shell commands, writes, job runs, grants, or secrets operations.

## Suggested first resumed work

1. Resolve the six design decisions above with Ravi/product owner.
2. Replace local Parquet publication with a Delta implementation and atomically publish a run manifest.
3. Add integration tests against an isolated Delta catalog/schema.
4. Implement MLflow experiment/registry configuration once workspace details exist.
5. Add the business-validation gate before enabling any campaign-facing output.

## Useful files

- `README.md` — local setup and pipeline scope.
- `docs/DESIGN.md` — revised design decisions.
- `src/user_segmentation/features.py` — feature-snapshot contract.
- `src/user_segmentation/modeling.py` — evaluation, gates, labels, and known statistical choices.
- `src/user_segmentation/publish.py` — local publication implementation and its transactional limitation.
- `tests/` — regression tests added during adversarial review.
