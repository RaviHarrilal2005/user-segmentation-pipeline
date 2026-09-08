# Revised technical design

## Scope and placement

The event layer can be large and belongs in Delta Lake. Bronze preserves the source payload and ingestion metadata; Silver validates a versioned schema, deduplicates `event_id`, applies a documented bot policy, and creates an immutable feature snapshot keyed by `as_of_date`, input Delta version, and feature-version. Spark is appropriate for that work if data is already governed in Databricks.

The modeling population is expected to be about 100,000 users with six numeric features. It is fitted with sklearn on a single job node. There is no distributed-compute claim or four-node, 15-minute performance claim.

## Time and history contract

Each run supplies `as_of_date`; the 30-day half-open interval is `[as_of_date - 29 days, as_of_date + 1 day)`. Late events are accepted until the configured correction horizon; affected feature snapshots are backfilled as new immutable versions. The serving table contains only the newest approved snapshot, while `segment_history` is append-only and includes `run_id`, `feature_snapshot_id`, `as_of_date`, model version, and publication timestamp.

## Features and modeling

Non-negative count, duration, and spend features receive `log1p` before scaling. The transform is logged and is not a substitute for a business rule: high-value users also receive an explicit percentile-derived tail flag for profiling. PCA is omitted for the current six-feature version because feature-space centroids are the useful explanation. It may be introduced only for a documented high-dimensional feature set after reporting loadings and inverse-transformed centroids.

KMeans candidates (k=3..10) are scored on silhouette, inertia, bootstrap adjusted Rand index, and cluster-size shares. GMM is a challenger, scored on BIC and cluster balance. Exactly one algorithm and one `production_segment_id` may be published. Human labels are versioned profile descriptions, not a substitute for the numeric cluster definition.

## Promotion and privacy

Statistical gates reject tail-only clusters and unstable solutions. They do not promote a model. Promotion additionally requires an approved business outcome measurement and an explicit model-selection record. Reproducibility means replaying a pinned feature snapshot, code/environment lockfile, configuration, and model seed; it does not claim bit-identical distributed floating-point results.

`user_id` is a pseudonymous identifier, not anonymized data. Use a managed keyed HMAC/tokenization service, least-privilege access, retention/deletion workflows, and a documented GDPR lawful basis. Do not expose raw identifiers in MLflow artifacts or BI tables.
