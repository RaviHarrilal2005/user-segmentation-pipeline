# Real Retail Data (Online Retail II) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the existing segmentation pipeline on UCI Online Retail II with a retail feature set, measured 90-day validation, and a Databricks run, without changing the synthetic clickstream path.

**Architecture:** One pandas module (`retail.py`) owns cleaning, the point-in-time retail feature builder, repurchase outcomes and the retail config. A Spark twin (`databricks/retail_spark.py`) mirrors the feature builder under a parity test. Model and validation code read a configured spend column instead of the hardcoded `total_spend_usd`. The Databricks job gains `--feature-set retail`.

**Tech Stack:** Python 3.13, pandas, scikit-learn, PySpark 3.5 + Delta, openpyxl (new `retail` extra), Databricks Asset Bundles.

**Spec:** `docs/superpowers/specs/2026-12-08-real-retail-data-design.md`

## Global Constraints

- The synthetic clickstream path and its tests do not change behavior; the existing suite (117) stays green.
- No gate or threshold is loosened.
- No feature reads data after `as_of_date`; no outcome reads data on or before it.
- The dataset is never committed. Data lives in `~/Projects/data/online_retail_ii/`.
- Defaults: lookback 365 days, `as_of_date` 2011-08-31, outcome horizon 90 days.
- Ruff line length 100. Run tests with `JAVA_HOME="$(brew --prefix openjdk@17)" ../.venv/bin/python -m pytest -q`.
- Retail Delta tables are separate from the synthetic ones: `silver_retail_transactions`, `retail_feature_snapshots`, `retail_segment_history`, `retail_segment_run_manifest`, `retail_current_segments`.

## Review Focus

1. A customer whose only purchases are before the lookback window: excluded from features, but their history still counts toward someone's tenure only if they are in the window. Test: `test_customer_outside_window_is_absent`.
2. A purchase timestamped late on `as_of_date` counts in features (recency 0) and not in outcomes. Test: `test_as_of_day_purchase_in_features_not_outcomes`.
3. Outcome window not covered by the data (as_of too late): must raise, not silently report zeros. Test: `test_outcomes_refuse_uncovered_horizon`.
4. Customer IDs arrive as floats from Excel (`12345.0`): `user_id` must be `"12345"`. Test: `test_clean_normalizes_customer_id`.
5. Spark and pandas disagree on day boundaries for naive timestamps. Covered by the parity test with timestamps at 00:00 and 23:59.

---

### Task 1: Configurable spend column

**Files:**
- Modify: `src/user_segmentation/config.py` (add `spend_column: str = "total_spend_usd"` to `SegmentationConfig`)
- Modify: `src/user_segmentation/modeling.py` (`_label_profiles`, baseline call, tail flag, `_COUNT_COLUMNS` check)
- Modify: `src/user_segmentation/business_validation.py` (`validate_business_outcome` gains keyword `spend_column: str = "total_spend_usd"`)
- Test: `tests/test_modeling.py`, `tests/test_business_validation.py`

**Interfaces:**
- Produces: `SegmentationConfig.spend_column`; `_label_profiles(assignments, features, spend_column)`; `validate_business_outcome(..., spend_column="total_spend_usd")`.
- `_COUNT_COLUMNS` becomes "every feature column except `spend_column`" for the non-negative check, which for the clickstream defaults is the same set as today.

- [ ] Step 1: Write `test_train_and_select_uses_configured_spend_column`: rename `total_spend_usd` to `spend_x` in the existing modeling fixture, pass `feature_columns` with `spend_x` and `spend_column="spend_x"`, and assert the run is production-eligible with the same champion as the unrenamed run.
- [ ] Step 2: Write `test_validation_uses_configured_spend_column` in the same way against an existing passing validation fixture.
- [ ] Step 3: Run both; expect KeyError on `total_spend_usd`.
- [ ] Step 4: Implement. The tail flag column stays named `high_value_threshold_usd` (a published schema column; renaming it is out of scope).
- [ ] Step 5: Full suite green, ruff clean. Commit `feat: read spend column from config`.

### Task 2: Cleaning, retail features, outcomes, config (`retail.py`)

**Files:**
- Create: `src/user_segmentation/retail.py`
- Test: `tests/test_retail.py`

**Interfaces (produces):**
- `RETAIL_FEATURE_VERSION = "1.0.0"`
- `RETAIL_FEATURE_COLUMNS = ("user_id", "recency_days", "frequency_invoices", "total_spend_gbp", "avg_basket_gbp", "distinct_products", "tenure_days", "as_of_date")`
- `RETAIL_MODEL_FEATURES` = those minus `user_id` and `as_of_date`.
- `clean_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]`. Input columns are the UCI names. Output columns: `invoice, stock_code, quantity, price_gbp, line_total_gbp, invoice_at, user_id, country`. Steps in this order, each counted in the audit under these keys: `duplicate_lines`, `no_customer_id`, `cancellations`, `non_product_lines`, `non_positive_quantity_or_price`. Plus `rows_in`, `rows_out`, `customers_out`.
- `NON_PRODUCT_CODES = {"POST", "DOT", "M", "m", "C2", "D", "S", "B", "BANK CHARGES", "ADJUST", "ADJUST2", "AMAZONFEE", "CRUK", "PADS", "TEST001", "TEST002"}` plus any code starting with `gift_` (gift vouchers). These come from profiling the dataset on 2026-12-08.
- `build_retail_features(tx: pd.DataFrame, as_of_date: date, lookback_days: int = 365) -> pd.DataFrame`, using the same half-open window as `features.py`. `tenure_days` counts from the first purchase at any time before `as_of_date + 1 day`. Raises if `lookback_days < 1`.
- `repurchase_outcomes(tx, user_ids, as_of_date, horizon_days=90) -> pd.DataFrame` with columns `user_id, outcome_value, outcome_date`. The value is 1 if the customer has an invoice in `[as_of+1d, as_of+1d+horizon)`. The date is `as_of + horizon days`. Every id in `user_ids` gets a row. Raises if the max `invoice_at` is earlier than the window end minus one day.
- `retail_config(as_of_date: date, **overrides) -> SegmentationConfig` with `lookback_days=365`, `feature_columns=RETAIL_MODEL_FEATURES` and `spend_column="total_spend_gbp"`.

- [ ] Step 1: Tests: `test_clean_counts_each_rule` (a hand-made frame with one row per rule; asserts the exact audit dict); `test_clean_normalizes_customer_id`; `test_features_hand_computed` (two customers; asserts every column value); `test_customer_outside_window_is_absent`; `test_tenure_uses_pre_window_history`; `test_as_of_day_purchase_in_features_not_outcomes`; `test_outcomes_cover_every_user_with_zeros`; `test_outcomes_refuse_uncovered_horizon`; `test_retail_config_columns`.
- [ ] Step 2: Run; expect ImportError.
- [ ] Step 3: Implement.
- [ ] Step 4: Green and ruff clean. Commit `feat: retail cleaning, features and repurchase outcomes`.

### Task 3: Fetch script and local end-to-end run

**Files:**
- Create: `src/user_segmentation/retail_cli.py` with two subcommands.
- Modify: `pyproject.toml` (extra `retail = ["openpyxl>=3.1"]`; script `segmentation-retail = "user_segmentation.retail_cli:main"`)
- Test: `tests/test_retail.py` (`test_run_end_to_end_on_small_frame`, using a generated two-year frame of about 600 customers so the modeling gates can run)

**Interfaces:**
- `fetch --zip PATH --out DIR`: reads both sheets (dtype str for Invoice, StockCode and Description). Writes `DIR/raw.parquet`, `DIR/clean.parquet` and `DIR/clean_audit.json`, and records the zip's SHA-256 and the source URL `https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip` in the audit.
- `run --clean PATH --as-of-date D --output DIR [--approved-by NAME]`: features → `train_and_select(retail_config)` → outcomes → `validate_business_outcome(..., validation_kind="measured", spend_column="total_spend_gbp", approved_at=today)`. Writes `summary.json` (population, champion, candidate gates, validation result and stats) and prints it. Exit code 2 if the model is rejected.

- [ ] Step 1: Write the end-to-end test calling `run_retail(clean_df, as_of_date, output_dir)`, which the CLI wraps. Assert `summary.json` exists, has the population count, and that `validation.kind == "measured"`.
- [ ] Step 2: Implement, then run the test.
- [ ] Step 3: Run for real: `fetch`, then `run --as-of-date 2011-08-31`. Record the audit and summary numbers for Task 6.
- [ ] Step 4: Commit `feat: retail fetch and local run`.

### Task 4: Spark retail builder and parity

**Files:**
- Create: `src/user_segmentation/databricks/retail_spark.py` with `build_retail_features_spark(tx: DataFrame, as_of_date: date, lookback_days: int = 365) -> DataFrame` and `validate_retail_silver_schema(tx: DataFrame) -> None`
- Test: `tests/test_retail_spark_parity.py`

- [ ] Step 1: Parity test. Use the same transactions as `test_features_hand_computed`, plus generated ones with timestamps at 00:00 and 23:59 on window edges. Assert frames are equal after sorting by `user_id`, comparing floats at 1e-9.
- [ ] Step 2: Implement, mirroring the pandas logic step by step (half-open window; `datediff` on `to_date`; tenure from the min over all rows before the window end).
- [ ] Step 3: Green. Commit `feat: spark retail feature builder with parity test`.

### Task 5: Job support and Databricks run

**Files:**
- Modify: `src/user_segmentation/config.py` (`feature_set: str = "clickstream"`, closed set `("clickstream", "retail")`)
- Modify: `src/user_segmentation/databricks/schema.py` (`feature_snapshot_id` gains keyword `feature_version: str = FEATURE_VERSION`)
- Modify: `src/user_segmentation/databricks/job.py` (`--feature-set`, `--lookback-days` default by feature set; `build_snapshot` branches. Retail: validate the retail schema, no bot filter with audit (0, 0), the retail builder, and a snapshot id with `RETAIL_FEATURE_VERSION`. Config built with `retail_config` when retail.)
- Create: `src/user_segmentation/databricks/retail_load.py` with entry point `segmentation-retail-load --source PATH --table NAME` (parquet → Delta overwrite)
- Create: `resources/retail_job.yml` (two tasks: load, then segment with `--feature-set retail` and the retail tables; no schedule)
- Test: `tests/test_job_integration.py` (`test_retail_job_publishes_or_rejects_cleanly` on a small Delta table)

- [ ] Step 1: Write the integration test; run; expect failure.
- [ ] Step 2: Implement; green; ruff.
- [ ] Step 3: Upload `clean.parquet` to a UC volume: `databricks fs cp ... dbfs:/Volumes/workspace/segmentation_dev/<volume>/`. Create the volume first if missing.
- [ ] Step 4: `databricks bundle deploy -t dev`, then `databricks bundle run retail_segmentation -t dev`. Record the timings and the outcome. Keep the approval flags unset; the approval is Ravi's.
- [ ] Step 5: Commit `feat: retail feature set in the Databricks job`.

### Task 6: Docs

**Files:**
- Modify: `README.md` (opening section: two data modes. New "Online Retail II" section with the cleaning audit table, raw rows versus modeled customers, champion or rejection reason, validation stats, the Databricks run, and the attribution "Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository, CC BY 4.0".)
- Modify: `NEXT_SESSION.md` (untracked): the synthetic-only decision is replaced.

- [ ] Step 1: Write, using only numbers recorded in Tasks 3 and 5.
- [ ] Step 2: `graphify update .`. Full suite and ruff. Commit `docs: real retail data results`.
