# Next-session handoff — User Segmentation Pipeline

Last updated: 2026-09-09

## Current state

The project is a deliberately right-sized batch segmentation reference, not a distributed ML demo. Delta/Spark is intended for governed event ingestion and feature snapshots; sklearn is intended for the roughly 100k-row per-user modeling population.

- Tests: `58 passed` (full suite, Spark included). Spark needs unsandboxed local
  socket access to start Py4J.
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

- Point-in-time feature creation with early validation of the required Silver event
  columns/types, event deduplication, purchase-only spend, empty-window schema
  preservation, and calendar-day recency.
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
   asset bundle.
7. **The pipeline has run end to end on the real workspace.** A `dev` deployment over 1,474,095
   synthetic events and 20,000 users published 20,000 rows (`kmeans`, k=3, labels
   Mid-spend/Active 7,982, Mid-spend/Dormant 6,165, High-spend/Active 5,853) into
   `workspace.segmentation_dev`, with full provenance in `segment_run_manifest`. Four defects
   surfaced that only a real workspace could expose:
   - **Delta references were path-only.** The bundle passes Unity Catalog names, but the code
     used `.load()`/`.save()`/`DeltaTable.forPath`, which treat a UC name as a relative path.
     All Delta access now goes through `databricks/delta_io.py`, which resolves name-vs-path
     once; the tests still pass paths and stay hermetic.
   - **`package_name` was the import package.** Databricks resolves a wheel by its *distribution*
     name, so `user_segmentation` failed with "wheel ... could not be found". It is now
     `user_segmentation_pipeline`.
   - **`.cache()` is rejected on serverless** (`[NOT_SUPPORTED_WITH_SERVERLESS] PERSIST TABLE`).
     The bot-filter audit is now two single-pass aggregations instead.
   - **The classic job cluster could not be created** — this workspace is serverless-only. The
     job moved to a serverless `environments` block. Two things `new_cluster` used to carry are
     now handled elsewhere and commented as such in `resources/segmentation_job.yml`: the UTC
     session timezone that Spark/pandas parity depends on is set in `job.main()`, and driver
     sizing is no longer expressible at all.
   - **Successful runs take 17-19 minutes**, exceeding the 15-minute operational budget; the
     measured breakdown is under unresolved issues.
     `job.py` now emits snapshot-ready, model-input-ready, model-evaluated, and published elapsed
     timings so the next run can identify whether Spark preparation or candidate fitting is the
     bottleneck before tuning defaults or changing compute.

8. **A wheel now carries its own build identity.** The first workspace run published
   `code_version=unknown`: `provenance.code_version` shells out to `git rev-parse` against the
   installed package directory, which finds nothing in a wheel, so the field was blank in exactly
   the environment the audit trail exists for. `_build/backend.py` is an in-tree PEP 517 wrapper
   around setuptools that writes the build's git sha (with a `-dirty` suffix for an unclean tree)
   into a generated `user_segmentation/_build_info.py`; `code_version` prefers live git and falls
   back to that stamp, so a checkout reports its real state and a wheel reports the build it came
   from. The 2026-09-09 run published `code_version=31d0019` where the 2026-09-08 run before it
   published `unknown`, and both rows are still in `segment_run_manifest`. The generated module is
   a build artifact and is gitignored. Any packaging change that bypasses the PEP 517 backend --
   vendoring the source into a notebook, say -- takes the stamp with it and silently restores
   `unknown`.

9. **The business-validation and stability work was reviewed and corrected.** Six defects, all
   found by reading the commits rather than by a failing test:
   - **The stability estimator measured a different model than the one that ships.** The resample
     fits had been dropped to `n_init=1` (from 30 for KMeans, 5 for GMM) as a cost saving. On the
     20k-user workspace data that costs KMeans 0.185 ARI at k=6 and 0.207 at k=10 while barely
     moving GMM, because KMeans depends far more on restarts. Stability is the algorithm-neutral
     tiebreak between the two finalists, so the saving biased that tiebreak toward GMM by
     construction -- the same defect class that ranking candidates on silhouette used to cause,
     reversed. **Correction:** that saving was first described here as roughly twenty seconds,
     measured on a laptop. It does not transfer. On the serverless driver the grid's stability
     phase is 889.6s, and the reduced budget cuts grid stability by 80% locally (42.2s to 8.2s),
     so on the driver it was worth something closer to twelve minutes. The bias argument is
     unaffected and the fix stands -- a selection metric is not the place to buy runtime -- but
     the trade being refused was a large one, not a trivial one, and the honest levers below are
     weaker than the one removed. `n_init` is now a required argument of `_fit`, supplied
     from `kmeans_n_init`/`gmm_n_init` for both the production fit and the resamples, with a test
     asserting they cannot diverge. Tune cost with `bootstrap_runs`, which pays in precision and
     shows up in the reported interval. On this dataset the selected model did not change --
     k=3 is stable enough that restarts do not matter there -- so this was a latent bias, not a
     wrong published model.
   - **The reported stability bounds were named a confidence interval.** They are the 2.5th and
     97.5th percentiles of pairwise scores that share fits and held-out rows, so they have no
     coverage guarantee. Renamed to `stability_ari_spread_low`/`_high`.
   - **The approval record polluted `config_digest`.** `business_outcome_approval` lives on
     `SegmentationConfig` and so was swept into `asdict`, meaning two identical models signed off
     by different people hashed differently. The digest exists to tell runs apart by what can
     change a result; an approver cannot.
   - **The approval gate ran after the model fit.** It checks a config field known at
     argument-parse time, so an unapproved run spent most of seventeen minutes before rejecting.
     It is a precondition and is now checked before any Spark work.
   - **`mergeSchema=true` was left on permanently for the run manifest.** That was enabled for a
     one-off additive provenance migration, but as a standing setting it means the table deciding
     what is servable silently absorbs any column a future bug adds. It is now enabled only while
     an existing manifest is genuinely missing a column this build writes.
   - **A demo approval was indistinguishable from a real one.** `synthetic_future_outcomes`
     builds outcomes that separate by segment, so validating against them approves by
     construction, and the minted `validation_id` looked exactly like one earned on measured
     behaviour once it reached `segment_run_manifest`. The id now carries an `outcome_source`
     prefix -- `measured-` or `synthetic-` -- so the manifest records what a campaign was
     signed off against.
   - **Business validation could approve on a subset, and was rigorous about one criterion only.**
     The outcome join is inner, so a partial outcome file silently shrank the evidence base;
     coverage is now measured and gated at 80%. The outcome-rate spread took max minus min over
     the segments and then applied a plain 1.96-sigma bound to that selection, which is a
     winner's-curse estimate that tightens as you search more segments; the bound is now widened
     by the number of pairwise comparisons. And the AUC lift was a bare point estimate beside an
     interval-checked spread; both models now score on identical folds so the lift is a paired
     per-fold difference that must clear zero, not merely average above it.

10. **Publication now has an inverse.** Runtime measurement runs were published into
   `workspace.segmentation_dev` while profiling, and one of them ended up in
   `current_segments` -- because nothing could take a run out of serving. Anything that
   reached the manifest was servable for good, and the only way to displace it was to publish
   another run on a later `as_of_date`, which is a second problem rather than a fix.
   `withdraw_run` appends a withdrawal row carrying the reason, and serving selection now
   resolves each `run_id` to its latest status. Nothing is deleted: `segment_history` keeps all
   six runs and 118,799 rows, and the manifest keeps both the publication and the withdrawal, so
   the record still shows what was served and when. `segmentation-withdraw` is the operator
   entry point. The two probe runs are withdrawn and serving is back on
   `9e26b2f8-97fb-4f46-a86b-b283d23e144a` (as_of 2026-09-09, 19,814 users).

## Important unresolved issues

1. **No business-outcome gate.** The spend-quantile ARI gate is a smoke alarm; an uneven monotonic
   spend partition can evade it. The code now requires a complete business-outcome approval record
   before campaign publication, but product must still define and measure held-out campaign lift,
   conversion/retention differentiation, or incremental predictive value against an explicit
   spend-tier baseline before it can issue that approval.
   `business_validation.py` now implements those offline criteria for public or synthetic outcome
   data. On the 120-user fixture in `tests/test_business_validation.py` it approves with a
   38.3-point outcome-rate spread (22.3-point lower bound after correcting for having searched
   the segments for extremes) and a 0.297 AUC lift whose paired lower bound is 0.049. Read that
   lift with care: the spend baseline scores 0.354 there, below chance, because spend is
   independent of the outcome by construction. The fixture validates the gate's mechanics, not
   causal business impact.
2. **Feature policy requires product ownership.** Decide whether `total_spend_usd` means net
   revenue (including refunds) or gross purchases plus an explicit refund feature. The signed
   transform preserves negative values but does not resolve the semantic choice.
3. **Only `dev` has run, and only by hand.** The `prod` target, its service principal, the
   `UNPAUSED` schedule, and MLflow experiment/registry wiring are all still untested. Every run so
   far was driven with explicit `--python-params`; the scheduled parameterisation
   (`{{job.trigger.time.iso_date}}`) has never fired. The compute is Free-Edition-shaped
   serverless, so cluster sizing behaviour on a paid workspace is also unobserved.
4. **Correction-horizon cost and availability policy.** `backfill_as_of_dates` compares each
   candidate date's raw event-window multiset at the current Delta version with the version recorded
   by its latest complete manifest row, and skips byte-identical windows. If Delta retention has
   vacuumed the old version (or it otherwise cannot be compared), it corrects conservatively. A
   rejected historical correction is logged and does not block the scheduled date: a historical gate
   result must not silently leave serving on yesterday's cohort.
   Proved on the workspace: the 2026-09-09 run logged `CORRECTION_SKIPPED as_of_date=2026-09-08
   reason=unchanged_event_window source_delta_version=0` and performed one model selection instead
   of two, and serving stayed on 2026-09-09 across two runs published seventeen minutes apart for
   the same `as_of_date`, so the same-date tie-break on `published_at` holds against real Delta
   tables and not only in tests.
   It is still not a complete dependency detector. It reads two Spark windows per changed-version
   candidate and treats rows outside the timestamp window as irrelevant; because bot filtering is
   session-global, a late event outside a window but in a session inside it can change bot
   classification without being detected. Add reliable arrival semantics or make bot filtering
   window-local before claiming otherwise.
5. **End-to-end runtime is outside the operating budget.** The instrumented run measured
   the 15-minute completion budget the job description claims. Measured on the driver, with
   phase timing now emitted by the job (`MODEL_EVALUATED ... fit_s= silhouette_s= stability_s=`):

   | phase | driver | same grid, 10-core laptop |
   |---|---|---|
   | Spark snapshot build | 21.1s | -- |
   | count + `toPandas` | 1.7s | -- |
   | candidate `fit` | 93.6s | 4.6s |
   | `silhouette` | 62.6s | 20.4s |
   | **`stability`** | **889.6s** | 37.4s |
   | publication | 19.2s | -- |
   | serverless overhead | ~76s | -- |
   | **total run** | **1164.8s (19m25s)** | ~62s of modelling |

   This is not a pipeline efficiency problem. Spark and publication together are 40s; stability
   resampling alone is 76% of the run. Nor is it thread starvation -- locally the stability phase
   is the same at one thread as at ten. The driver simply runs many small fits about twenty times
   slower than a laptop, while the vectorised silhouette is only about three times slower.

   Four honest options, none of them free, in order of preference:
   - **Bigger driver / paid compute.** Costs nothing statistically; the grid is 62s on a laptop.
     Free Edition serverless is the actual constraint.
   - **Lower `bootstrap_runs`.** Measured locally over the whole grid: 12 runs 42.2s (66 pairs),
     10 runs 89%, 8 runs 76%, 6 runs 57%. The k=10 KMeans estimate moves 0.9425 -> 0.9250 at 8
     runs and 0.9057 at 6, and the reported spread barely moves. Pro-rated to the driver, 8 runs
     saves about 3.5 minutes and 6 runs about 6.5 minutes -- 6 runs would meet the budget. It
     costs precision, visibly, in a number that is already reported.
   - **Lower `kmeans_n_init`/`gmm_n_init` for BOTH the production fit and the resamples.** Large
     saving and still honestly measured, because the shipped model and its stability estimate
     move together. It does ship a genuinely worse-fitted model.
   - **Narrow `k_values`.** Cheapest to reason about, and gives up candidates.

   What must NOT happen again is lowering the resample budget alone, which buys the time by
   biasing the algorithm tiebreak rather than by giving anything up.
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
- Deployed and run: `databricks bundle deploy -t dev` then `bundle run segmentation_nightly`.
  The workspace accepts serverless compute only, so that was a constraint rather than a choice.
- Bundle variables for this workspace live in `.databricks/bundle/dev/variable-overrides.json`,
  which is gitignored, so no workspace-specific catalog or personal address is committed.

The MCP server intentionally exposes only version/profile status, job discovery, and Unity Catalog discovery. It does not allow arbitrary shell commands, writes, job runs, grants, or secrets operations.

## Suggested first resumed work

1. Decide how to close the runtime gap; see the measured breakdown under unresolved issues. This
   needs a decision about statistical cost or compute, not a code fix.
2. Define and measure the business outcome required for an approval record, then configure the
   five approval parameters before campaign publication.
3. Resolve net-vs-gross revenue semantics with the product owner.
4. Add a reliable Silver arrival timestamp if targeted late-event corrections are needed; otherwise
   retain the seven-day broad recomputation policy.
5. Wire MLflow experiment/registry configuration in the validated workspace.

## Useful files

- `src/user_segmentation/databricks/delta_io.py` — the single place that decides whether a
  Delta reference is a Unity Catalog name or a path.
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

## Reproducing the workspace run

The source table is synthetic and was generated for validation, not shipped with the repo.
It holds four behavioural archetypes chosen so the clusters are *not* a spend ordering,
which is what lets the run clear `max_baseline_ari` on structure the spend-quantile rule
cannot reproduce.

```bash
databricks bundle deploy -t dev
databricks bundle run segmentation_nightly -t dev --python-params \
  '--events,workspace.segmentation_dev.silver_events,--feature-snapshots,workspace.segmentation_dev.feature_snapshots,--history,workspace.segmentation_dev.segment_history,--manifest,workspace.segmentation_dev.segment_run_manifest,--current,workspace.segmentation_dev.current_segments,--as-of-date,2026-09-08'
```

The explicit `--python-params` override is what a manual run needs; the scheduled run
substitutes `{{job.trigger.time.iso_date}}` for `--as-of-date` and has not been exercised.
