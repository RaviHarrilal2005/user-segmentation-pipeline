# Next-session handoff — User Segmentation Pipeline

Last updated: 2026-09-11

A deliberately right-sized batch segmentation reference, not a distributed ML demo. Delta/Spark
does governed event ingestion and feature snapshots; sklearn does the ~100k-row per-user
modelling population on a single node.

**All data here is generated and there are no real users.** That is a settled decision, not a
gap waiting to be filled: `synthetic` is a supported validation kind, recorded per run, and the
`measured` path stays implemented for the case that never comes. Do not add language claiming
campaign lift, revenue impact, or observed customer behaviour — see README's opening section.

## Start here

```bash
cd ~/Projects/user-segmentation-pipeline
JAVA_HOME="$(brew --prefix openjdk@17)" ../.venv/bin/python -m pytest -q   # 117 passed
../.venv/bin/python -m ruff check .                                        # clean
```

- Python environment: the `.venv` **beside** the project directory, not inside it.
- Spark tests need `JAVA_HOME` (Homebrew's openjdk@17 is not on PATH) and unsandboxed local
  socket access to start Py4J.
- Git: `main`, pushed to `origin`
  (`github.com/RaviHarrilal2005/user-segmentation-pipeline`, private), working tree clean when
  this was written. Read the sha from `git log`, not from here — a handoff that pins its own
  commit is wrong the moment it is committed. A Codex session shares this tree, so check anyway.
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
| Manifest | 9 runs, 14 rows: 4 complete, 5 withdrawn. Has `business_validation_kind`; the 12 rows predating it read `NULL` |
| Deployed wheel | stamped `4aae130-dirty` — current with `src/` on `main`; the `-dirty` is untracked files only, see below |
| Tracking | experiment `1974456765616304`, `/Users/rharrilal2023@fau.edu/user-segmentation-pipeline`; no registered model |

To read the deployed stamp rather than trusting the row above, export the wheel and open
`user_segmentation/_build_info.py` inside it:

```bash
databricks workspace export \
  "/Workspace/Users/rharrilal2023@fau.edu/.bundle/user-segmentation-pipeline/dev/artifacts/.internal/user_segmentation_pipeline-0.1.0-py3-none-any.whl" \
  --file /tmp/deployed.whl --format AUTO
python3 -c "import zipfile;print(zipfile.ZipFile('/tmp/deployed.whl').read('user_segmentation/_build_info.py').decode())"
```

A `-dirty` suffix means `git status --porcelain` printed anything at build time — and that
includes **untracked** files, not only modified tracked ones. So it overstates: the current
deployed wheel is stamped `4aae130-dirty` because `.claude/`, `.codex/`, `CLAUDE.md`,
`AGENTS.md`, and `graphify-out/` sit untracked in this tree, while no tracked file differed and
none of those files is packaged. Before concluding a dirty wheel shipped uncommitted code, run
`git status --porcelain --untracked-files=no` against the build tree, or compare the wheel's
`.py` files to `git show <sha>:src/...`. `_build/backend.py` now ignores untracked files, so
this over-report stops with the next deploy; wheels already deployed keep the stamp they have.
To decide whether a stamp behind `HEAD` actually matters, run `git log <stamp>..HEAD --stat` and
look for paths under `src/`: this file changes far more often than the code does, and a run of
documentation commits does not need a redeploy. Anything under `src/` does.

**Redeployed 2026-09-10; the wheel is current.** `databricks bundle deploy -t dev` rebuilt from
`4aae130`, so the `validation_kind` feature and the model signature are now what the workspace
runs. Probe `cd8ea08c` (Databricks run `180896368824600`, as_of 2026-09-10) then exercised both
things that changed with it: it published with the full approval record including
`--validation-kind synthetic`, and it migrated the manifest, which gained
`business_validation_kind` with `synthetic` on the probe's rows. It was withdrawn by one-off run
`704763396549400`, which reported `now_serving=9e26b2f8`. Redeploy again whenever
`git log 4aae130..HEAD -- src/` is non-empty.

Bundle variables for this workspace live in `.databricks/bundle/dev/variable-overrides.json`,
which is gitignored so no workspace-specific catalog or personal address is committed. Losing
that file is why a fresh clone fails `bundle validate`; recreate it with `catalog: workspace`,
`schema: segmentation_dev`, an `alert_email`, an `mlflow_experiment`, and an
`mlflow_registered_model`. The last two default to empty — no tracking, and no registration — so
a clone without them still runs, it just records nothing. `schedule_pause` and
`service_principal` are also bundle variables, but their defaults are right for dev.

`business_validation_kind` was added by probe `cd8ea08c` through the same additive migration the
provenance columns used — schema merging is enabled only while a column this build writes is
genuinely missing, then off again. The 12 rows written before it read `NULL` there, which is
accurate: nothing recorded what those runs were validated against, and backfilling a guess would
be worse than the gap. A withdrawal copies the run's row, so a withdrawn run keeps its kind.

Withdrawn runs are runtime probes. They exist because measuring the job required publishing,
and publication is the last step. Withdraw any probe you publish — the exact command is under
"Running it" below — rather than leaving it in serving, and label its approval record so it
cannot read as a real one: those fields are free text and they land in `segment_run_manifest`
as provenance.

## Running it

Everything below names live workspace values — job id, table names, experiment path. Re-check
them against the table above, and against `databricks bundle validate -t dev`, before running any
of it. `README.md` covers first-time setup and CLI auth; this file assumes both are done.

The job **refuses to publish without a business-outcome approval record**, so a bare run exits 2
and now **fails the task** by design — it used to report SUCCESS, see open issue 8. Run
`836995058935932` is the one that demonstrated the fix, reporting FAILED with `SystemExit: 2`.
Triggering the job with no `python_params` at all is the cheapest way to exercise the scheduled
parameter list, including the `{{job.trigger.time.iso_date}}` substitution, for about 80 seconds
of compute. A manual run that should reach the model needs the full parameter list:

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
    "--business-evidence-uri","...",
    "--validation-kind","synthetic",
    "--correction-horizon-days","7",
    "--mlflow-experiment","/Users/rharrilal2023@fau.edu/user-segmentation-pipeline"]}'
```

Overriding `python_params` replaces the job definition's list entirely, so anything the job
normally passes — the correction horizon, the MLflow experiment — has to be repeated there,
which is why they appear above. `--lookback-days` is omitted because its default of 30 is what
the job uses; add `--mlflow-registered-model` if you are trying to exercise registration.

Prefer `jobs/run-now` over `bundle run`: `bundle run` cancels the run if the CLI process dies,
which has happened here.

To take a run out of serving, the `segmentation-withdraw` entry point runs as a one-off
`jobs/runs/submit` against the already-deployed wheel — there is no job resource for it. This
exact call withdrew probes `04f2ce56` on 2026-09-10 and `cd8ea08c` on 2026-09-11 (UTC), each
time restoring `9e26b2f8` to serving:

```bash
databricks api post /api/2.2/jobs/runs/submit --json '{
  "run_name": "withdraw <what and why>",
  "environments": [{"environment_key": "seg", "spec": {"client": "3", "dependencies": [
    "/Workspace/Users/rharrilal2023@fau.edu/.bundle/user-segmentation-pipeline/dev/artifacts/.internal/user_segmentation_pipeline-0.1.0-py3-none-any.whl"]}}],
  "tasks": [{
    "task_key": "withdraw",
    "environment_key": "seg",
    "python_wheel_task": {
      "package_name": "user_segmentation_pipeline",
      "entry_point": "segmentation-withdraw",
      "parameters": [
        "--history","workspace.segmentation_dev.segment_history",
        "--manifest","workspace.segmentation_dev.segment_run_manifest",
        "--current","workspace.segmentation_dev.current_segments",
        "--run-id","<segment run_id, not the Databricks run id>",
        "--reason","<why>"]}}]}'
```

`--run-id` is the UUID from the job's `PUBLISHED run_id=` line, not the numeric Databricks run
id, and it repeats for multiple runs. The task prints `WITHDRAWN ... now_serving=` and then
`SERVING run_id=`, which is how you confirm what took over. The wheel path is the deploy target,
so it points at whatever `bundle deploy` last uploaded.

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
- Offline outcome validation against a spend-tier baseline, gated on approval provenance, with
  the kind of outcomes recorded per run: `validation_kind` is one of `synthetic` or `measured`,
  required alongside the rest of the approval record, and written to `segment_run_manifest` as
  its own column rather than as a prefix inside the validation id.
- MLflow tracking wired into the job: off unless an experiment is configured, fatal at parse time
  if configured without MLflow installed, degrading (never fatal) if it breaks mid-run. It fills
  the `artifact_uri` manifest column and tags the Delta run id back onto the MLflow run.
  Registration takes *both* gates: a statistically rejected run never reaches `log_model` at all,
  and an eligible one is registered only if it also carries an approval record. Approval is an
  additional authorization on top of the statistical gates, not a substitute for them.
- A local CLI and a Databricks asset bundle that builds the wheel it deploys.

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
3. **Only `dev` has run, and only by hand.** The `prod` target, its service principal, and the
   `UNPAUSED` schedule are still untested, as is the MLflow *registry* path — no model has been
   registered, because that needs an approval record. Compute is Free-Edition serverless, so
   paid-workspace behaviour is unobserved. Three things that were untested no longer are:
   `{{job.trigger.time.iso_date}}` substitutes correctly (run 365529016747659 resolved
   `as_of_date=2026-09-10`), `mlflow` imports on the serverless driver, and a run carrying
   `--validation-kind synthetic` publishes and migrates the manifest (probe `cd8ea08c`). The
   registry path still has not run, though nothing blocks it now: a synthetic approval record
   is an approval record.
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
6. **Runtime margin is thin and environment-specific.** 9m54s to 11m41s across the three
   6-resample runs against a 15-minute budget, with ~10% run-to-run variance observed. Those are
   job-internal times; wall-clock exceeded them by 38s to 82s in the two measurements that
   included serverless environment start. See the runtime note below before changing the candidate
   grid, the population, or `bootstrap_runs`.
7. **A rejected run now consumes its retry.** Making a rejection fail the task (see below) means
   the retry policy can no longer tell a rejection from an infrastructure failure, because
   Databricks cannot branch on why a task failed. `max_retries: 1` therefore costs one duplicate
   run per rejection — seconds for a missing approval record, which is checked before any Spark
   work, but a full run for a statistical-gate rejection, which will deterministically reject
   again. Alerting at all was judged worth that; revisit if rejections become routine.
8. **The alerting fix is the second defect found by running the job rather than reading it.**
   A rejected segmentation used to report `result_state: SUCCESS`: Databricks serverless invokes
   a `python_wheel_task` entry point in-process, inside an IPython shell, and discards the return
   value, so the non-zero status went nowhere and `on_failure` never fired. It was invisible
   because every earlier run either published or died on an infrastructure error — the rejection
   path's *result state* had never been looked at, only its log output. Treat any assertion in
   this file about what the deployed job does, as opposed to what the code says, as unverified
   until a run demonstrates it.
9. **The approval record's four remaining text fields are still free text.** `--validation-kind`
   is now a closed set that argparse and `BusinessOutcomeApproval.__post_init__` both enforce, so
   the honest-labelling hole this issue was opened for is closed by construction rather than by
   convention. What is still unverified is the rest: `--business-validation-id` and its three
   companions are strings nothing re-derives, so an id can be mistyped or carried over from a
   different validation run. The digest is built from `as_of_date|spread|lift|n` only, so an id
   binds the validation *result* and not the evidence that produced it — an id and an
   `evidence_uri` can come from different datasets with nothing noticing. This matters much less
   now that the kind cannot lie, which is why it is recorded rather than fixed. Note the limit of
   what the closed set buys: it stops a kind being invented, omitted, mistyped, or defaulted into,
   but nothing stops someone deliberately generating outcomes and validating them as `measured`.
   That is a property of any such gate, and the README says so rather than implying otherwise.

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

A third measurement, run `62926749669841` on 2026-09-10 with MLflow logging on: 639.8s total
(fit 93.7s, silhouette 66.5s, stability 433.4s) over 19,741 users. That is 9% under the 700.6s
column and consistent with the ~10% variance already noted, so tracking does not measurably move
the budget — but it is one sample, not a claim that logging is free.

A fourth, probe `cd8ea08c` (Databricks run `180896368824600`) on 2026-09-11 UTC from the
redeployed `4aae130` wheel, also with MLflow on: 593.6s total (Spark snapshot 21.1s, handoff
2.6s, fit 89.8s, silhouette 59.3s, stability 396.1s, publication and logging 24.2s) over 19,741
users. Stability is 67% of it. Wall-clock including serverless environment start was 675.7s
(677.3s for the third run), so budget comparisons need to say which clock they use; the
figures above are the job's own `elapsed_s`.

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

The deployed wheel is current as of this writing (see "Live workspace state"). Before any item
that runs the job, check `git log 4aae130..HEAD -- src/` and redeploy if it is non-empty.

1. **Deploy the stamp fix.** `_build/backend.py` now checks `git status --porcelain
   --untracked-files=no`, so untracked tooling files no longer mark a build `-dirty` while a
   modified tracked file still does. Both directions are tested against a real temporary
   repository and assert the exact stamp rather than the absence of `-dirty`, because `_git`
   swallows failures and an `unknown` stamp would satisfy a negative assertion; reverting the fix
   fails the untracked-files test. The workspace still runs the `4aae130-dirty` wheel, whose code
   is identical, so this needs a redeploy only to make the stamp honest — fold it into the next
   deploy that item 2 needs anyway, and confirm the new stamp carries no `-dirty`.
2. **Register a champion.** Nothing blocks this now. Experiment logging is wired and exercised on
   the workspace — probe run `04f2ce56` created the experiment, logged its candidates and
   champion, and put `dbfs:/databricks/mlflow-tracking/1974456765616304/d61df256.../artifacts`
   in the manifest's `artifact_uri`, which had been an empty column since it was added. The
   registry path needs a run carrying an approval record, and probe `cd8ea08c` showed a
   `synthetic` one is accepted end to end, so a manual run with the approval arguments plus
   `--mlflow-registered-model workspace.segmentation_dev.<model>` exercises it; for the scheduled
   job the name goes in `.databricks/bundle/dev/variable-overrides.json` instead. Registration is
   what promotes the logged champion. Label the approval record as honestly as the probes do,
   and decide before running whether the published run is a probe to withdraw or the new
   serving run — the registered version outlives the withdrawal either way.
3. **Get a real approval record.** Define and measure the business outcome, run
   `validate_business_outcome` against it, and pass the resulting six parameters, including
   `--validation-kind measured`. This is optional rather than blocking: `synthetic` is a
   supported kind, so the pipeline publishes honestly without it.
   `validate_synthetic_demo` does **not** shorten this. Its outcomes are a function of
   `segment_label` and nothing else, so the AUC lift it reports measures only that the generator
   used the labels — it approves by construction. It is worth exactly one thing: an approval
   record for the registry path in item 2, which needs *an* approval record rather than a
   meaningful one.
4. **Resolve net-vs-gross revenue semantics** with the product owner (open issue 2).
5. **Leave the schedule PAUSED until an approval can reach a scheduled run.** The substitution it
   depends on is verified — a run triggered with no `python_params` resolved
   `as_of_date=2026-09-10` from `{{job.trigger.time.iso_date}}` — but the scheduled path still
   cannot publish, and that is structural rather than a missing step: the job definition carries
   no approval record and cannot, because approval is a per-run human artifact, not a static
   parameter. So every scheduled run would reject, now fail, consume its retry, and email.
   Unpausing before that is solved trains you to ignore the alert that has only just started
   working. Someone has to decide how an approval reaches a *scheduled* run — a parameter the
   operator sets before each night, or a record the job looks up for its `as_of_date`.
6. **Make the champion loadable off this workspace.** The signature half of MLflow's warning is
   done (see below); the other half is not. Every run still warns that
   `user-segmentation-pipeline` is not on public PyPI, so anything loading the logged champion
   elsewhere has to install the wheel by hand. Either publish the wheel somewhere reachable or
   accept it and say so in the model description — a signature that says what the model takes is
   of limited use to someone who cannot import the module that defines `SignedLog1p`.
7. **Add a Silver arrival timestamp** if targeted late-event correction is wanted; otherwise keep
   the current window-comparison policy and its known blind spot.

### Done: the champion's input contract

`SegmentationRun` now carries `input_example`, and `tracking._signature_kwargs` turns it into an
MLflow signature at `log_model` time. Three choices are worth knowing before changing it:

- The example is **five per-column quantile rows, not the first five rows**. The features frame
  arrives via `toPandas()` and Spark does not order rows, so a positional slice would put a
  different example in each run's artifact for the same data. `quantile` also returns float64 for
  every column, which is what the model is actually fitted on (`to_numpy(dtype=float)`) — raw
  rows would advertise the integer count columns as `long` and describe an input the champion has
  never seen. Both properties have tests, and both tests fail if the example goes back to `head`.
- It is derived from the **feature matrix only** — never assignments, labels, or outcomes. The
  signature describes what the model takes in, and nothing about the run's conclusions.
- **A signature failure must not cost the logged model.** `_signature_kwargs` catches locally
  rather than letting the handler around `_log_run` take it, because that handler abandons the
  whole log and empties `artifact_uri` — throwing the champion away over a description of it.
  MLflow's own "logged without a signature" warning is then the accurate outcome.

The MLflow run also tags `business_validation_kind` alongside `business_validation_id` now. A
registered model gets read on its own, away from the manifest row it published, and an approval
id without its kind beside it is how generated outcomes come to read as measured ones.

## Useful files

- `src/user_segmentation/features.py` — the feature-snapshot contract.
- `src/user_segmentation/modeling.py` — evaluation, gates, labels, and the statistical choices.
- `src/user_segmentation/business_validation.py` — the outcome gate and its criteria, including
  both ends of the evidence window: outcomes after `as_of_date`, approval not before them.
- `src/user_segmentation/synthetic_outcomes.py` — demo-only generated outcomes. Draws are keyed
  on `user_id`, not row position, because the assignments frame arrives from `toPandas()`.
- `src/user_segmentation/publish.py` — local single-writer publication reference.
- `src/user_segmentation/databricks/delta_io.py` — the one place deciding whether a Delta
  reference is a Unity Catalog name or a path.
- `src/user_segmentation/databricks/publish_delta.py` — governed publication and withdrawal.
- `src/user_segmentation/databricks/job.py` — job driver, correction horizon, phase timing, and
  the `SystemExit` that makes a rejection fail its Databricks task.
- `src/user_segmentation/tracking.py` — the MLflow adapter, and the two failure policies it
  deliberately treats differently.
- `_build/backend.py` — PEP 517 wrapper stamping the build sha into the wheel.
- `databricks.yml`, `resources/segmentation_job.yml` — asset bundle and nightly job.
- `tests/test_spark_parity.py` — asserts the Spark and pandas builders agree; the guard against
  silent drift between two implementations of one feature contract.
- `docs/DESIGN.md` — design decisions and their reasoning.

## Working notes

- A Codex CLI session edits and commits this same working tree concurrently. Run `git status`
  and `git log` before starting and before committing; do not assume uncommitted work is yours.
- Read-only review by another agent has repeatedly earned its cost here, and the useful framing
  is "what in this is weaker than it looks", not "review this". Codex, given a diff plus the
  reasoning behind it, caught a test asserting only `exit code 2` that its own fixture would
  have produced anyway. Given this file instead of code, it caught a "see the runbook" pointing
  at a document that does not exist. A peer session found the row-order defect in
  `synthetic_outcomes.py`. Verify what comes back before acting on it: two of those three
  reports were right about the defect and imprecise about the cause, and the difference changed
  the fix — the ordering bug needed a permutation test, not the larger fixture that was
  suggested.
- Several defects here were found by reading diffs, not by failing tests — a passing suite is not
  evidence that a statistical change is sound. Nor is a green deploy evidence that the thing
  deployed is the thing you built: `bundle deploy` uploaded a stale wheel for three commits
  without a word. When a change claims a cost saving, measure it on the target environment: a
  laptop measurement of the stability budget was wrong by two orders of magnitude relative to the
  serverless driver.
