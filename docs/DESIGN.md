# Revised technical design

## Scope and placement

The event layer can be large and belongs in Delta Lake. Bronze preserves the source payload and ingestion metadata; Silver validates a versioned schema, deduplicates `event_id`, applies a documented bot policy, and creates an immutable feature snapshot keyed by `as_of_date`, input Delta version, and feature-version. Spark is appropriate for that work if data is already governed in Databricks.

The modeling population is expected to be about 100,000 users with six numeric features. It is fitted with sklearn on a single job node. There is no distributed-compute claim or four-node, 15-minute performance claim.

## Time and history contract

Each run supplies `as_of_date`; the 30-day half-open interval is `[as_of_date - 29 days, as_of_date + 1 day)`. The scheduled job has a configurable seven-day correction horizon: it reprocesses every previously completed `as_of_date` in that trailing window, oldest first, before it processes the scheduled date. This conservative policy is intentional: Silver does not yet retain a trustworthy arrival timestamp, so it cannot safely identify only dates affected by late events. Dates outside the horizon remain immutable unless an operator requests a manual backfill. Each correction makes a new immutable feature snapshot because it binds the current input Delta version. Serving chooses the largest `as_of_date`, then the latest publication for that date, so a historical correction cannot replace the newest campaign cohort. `segment_history` is the single source of truth and is append-only, carrying `run_id`, `feature_snapshot_id`, `as_of_date`, model version, and publication timestamp. A run becomes servable only when its `run_id` lands in `segment_run_manifest`, and that append is the commit point. `current_segments` is a derived materialisation of the newest complete run, so it holds no authoritative state and is rebuilt idempotently.

Writing serving and history as two independent writes is not a publication transaction: a crash between them leaves the two disagreeing, and two concurrent writers doing read-concatenate-replace lose one another's appends. Under this scheme a crash before the commit leaves orphan history rows that are never served, and a crash after it is repaired by re-running `rebuild_current`. Delta appends are ACID, so concurrent runs cannot clobber each other; the local parquet reference has the same shape but is single-writer.

## Features and modeling

Count, duration, and spend features receive `sign(x)*log1p(|x|)` before scaling. The signed form is not decoration: plain `log1p` forces a non-negative clip upstream, which maps a refunded whale onto a zero-spend lurker. Impossible negatives -- a negative session count or recency -- are rejected rather than clipped. The transform is logged and is not a substitute for a business rule: high-value users also receive an explicit percentile-derived tail flag for profiling. PCA is omitted for the current six-feature version because feature-space centroids are the useful explanation. It may be introduced only for a documented high-dimensional feature set after reporting loadings and inverse-transformed centroids.

Candidates (k=3..10) are scored on silhouette, inertia, held-out stability, cluster-size shares, and agreement with a plain spend-quantile cut. Stability is *repeated subsampling with common-held-out scoring*: each fit sees a random half and is scored only on rows it did not see, and two fits are compared on the intersection of their held-out sets. The halves are not disjoint from each other, so this is a subsampling estimate rather than a two-fold split; it replaces bootstrap out-of-bag, whose paired held-out set is only ~13% of rows and vanishes on small snapshots. Candidate diagnostics include the mean, 2.5th/97.5th percentile interval, and number of paired scores; because pairs share fits and held-out rows, that interval is descriptive rather than a formal confidence guarantee.

Each algorithm selects its own k on the criterion appropriate to it -- KMeans on silhouette, GMM on BIC -- and the two finalists then meet on algorithm-neutral ground (stability, then distance from the baseline rule). Ranking every candidate by silhouette would hand the championship to KMeans by construction, since silhouette rewards the compact Euclidean partitions KMeans optimises and GMM does not.

A candidate whose adjusted Rand index against a spend-quantile cut exceeds `max_baseline_ari` is rejected: if the clusters are the spend bins, the one-line rule is the better product. This is a smoke alarm, not proof of non-ordinal structure -- a monotone but uneven partition can still evade it -- so it sits alongside the business-outcome gate, not in place of it.

Exactly one algorithm and one champion may be published. Human labels come from population quantiles, never from ranking clusters against each other: cluster-relative ranking makes the vocabulary k-dependent, and at k=3 the smallest possible percentile rank is 1/3, which renders any `<= 0.25` branch unreachable. Labels carry `segment_mapping_version` so a stored label traces back to the rule that produced it.

## Promotion and privacy

Statistical gates reject tail-only clusters and unstable solutions. They do not promote a model. Campaign publication additionally requires a complete approved business-outcome record (validation ID, metric, approver, approval date, and evidence URI); the job rejects a statistical winner before it writes serving/history tables if any part is absent. The record is stored in the run manifest, alongside the model-selection provenance. Reproducibility means replaying a pinned feature snapshot, code/environment lockfile, configuration, and model seed; it does not claim bit-identical distributed floating-point results.

`user_id` is a pseudonymous identifier, not anonymized data. Use a managed keyed HMAC/tokenization service, least-privilege access, retention/deletion workflows, and a documented GDPR lawful basis. Do not expose raw identifiers in MLflow artifacts or BI tables.


## Two implementations, one contract

The Spark builder produces the production snapshot; the pandas builder backs the tests and the local CLI. Two implementations of one feature contract drift silently, so `tests/test_spark_parity.py` runs identical events through both and asserts identical output. The fixture carries the awkward cases on purpose -- same-day activity, refunds, basket values on non-purchase rows, duplicate `event_id`s, single-event sessions, out-of-window rows. Mutating either builder (spend counted over all event types, recency anchored on the window end) fails the parity test, which is how we know it is not vacuous.

Bot filtering is deliberately outside the feature builder. It changes which rows exist, so folding it in would make the parity test compare two different populations. Its cadence rule tests the *median* inter-event gap, not the minimum: a purchase is emitted by the same request as the click that triggered it, so real buying sessions routinely contain a zero-second gap, and a minimum-gap rule deletes the most valuable users in the population.

## Placement, restated with a measurement

100,000 users and six features: 8 candidates with full held-out stability complete in 54 seconds on one core. The modelling stage is single-node by measurement, not by preference. `MAX_DRIVER_POPULATION` makes the boundary explicit, so crossing it fails the job rather than degrading the driver.
