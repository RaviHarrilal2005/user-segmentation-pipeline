# Real retail data (Online Retail II) — design

Status: draft for approval, 2026-12-08

## Intent

Ravi wants the segmentation pipeline to run on real data so its resume entry stops carrying
"(developed on generated data)" and can truthfully say it segments about a million real
transactions. The pipeline currently runs only on generated clickstream events, and
`NEXT_SESSION.md` records synthetic-only as a settled decision. This design reverses that
decision on purpose. It adds a real dataset alongside the synthetic one and does not replace it.

The dataset is UCI's **Online Retail II** (id 502): about 1.07M invoice lines from a UK online
gift retailer, Dec 2009 to Dec 2011, licensed CC BY 4.0. Its columns are Invoice, StockCode,
Description, Quantity, InvoiceDate, Price (GBP), Customer ID and Country. It has no clicks or
sessions, so it gets its own feature set: RFM-style customer features.

A second payoff: two years of real history means the existing `measured` business-validation
path can run for the first time. Segment on data up to `as_of_date`, then check how well the
segments predict each customer's real purchasing in the following 90 days.

## Goals

- Load Online Retail II from the official UCI download, clean it, and record what was removed
  and why, with counts.
- A versioned **retail feature set** built point-in-time from transactions, with a pandas
  builder and a Spark builder that a parity test keeps identical (the same pattern as today).
- Run the existing model selection (KMeans vs GMM, every gate unchanged) on the retail features.
- Generate real 90-day outcomes from post-`as_of_date` transactions and run
  `validate_business_outcome` with `validation_kind="measured"`.
- Run the retail path end to end on Databricks (Unity Catalog volume → Delta tables → job), so
  the resume can say Databricks without qualification.
- Update the README with real-data results, including the gate outcomes even if the model is
  rejected, plus dataset attribution.

## Non-goals

- Removing or rewriting the synthetic clickstream path or its tests.
- Causal claims: no campaign lift, no revenue impact. The validation stays observational, as
  `business_validation.py` already states.
- Committing the dataset to the repo (same rule as today).
- Tuning gates or thresholds to make the real data pass.

## Anti-goals (failure even if it runs)

- Any feature that reads data after `as_of_date` (leakage).
- Outcomes computed from data on or before `as_of_date`.
- Loosening a gate, or quietly dropping customers, so a model gets published.
- Overstating it: "1M transactions" is the raw row count; the modeled population is customers
  (expected low thousands), and the README must say both.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | Map invoices onto the click schema (invoice = session + purchase; clicks and duration = 0) | Least code, but two of six features become constant noise and the mapping is a pretense. |
| **B (chosen)** | **Add a retail feature set beside the clickstream one** | More code: a second builder pair plus generalizing a few hardcoded column names. Every feature is real, and the measured validation fits naturally. |
| C | Replace the clickstream path with retail | Discards working code and most of the 117 tests. |

Ravi picked B.

## Design

### Data and cleaning

- A script downloads the UCI zip, reads both sheets of the xlsx (2009-2010 and 2010-2011), and
  writes one parquet file outside the repo. The download URL and a SHA-256 of the zip are
  recorded so a run can be traced to its input.
- Cleaning rules, each counted in an audit printed by the script and saved beside the parquet:
  - drop exact duplicate lines;
  - drop rows with no Customer ID (expected about a fifth of rows; RFM needs a customer);
  - cancellations (Invoice starting with `C`) and non-positive quantity or price: excluded from
    frequency and spend in v1 (see Builder's calls);
  - drop non-product stock codes (postage, manual adjustments, bank charges, fees; the exact
    list is the builder's call, written down in code with a comment).
- `user_id` = Customer ID as a string. It is already an anonymized number in the source.

### Retail feature set (`RETAIL_FEATURE_VERSION = "1.0.0"`)

Point-in-time at `as_of_date`, with a configurable lookback window (default 365 days, because
retail customers buy far less often than clickstream users act). One row per customer with at
least one purchase in the window:

| Column | Meaning |
|---|---|
| `recency_days` | Calendar days from the last purchase to `as_of_date` (same rule as today) |
| `frequency_invoices` | Distinct invoices in the window |
| `total_spend_gbp` | Sum of quantity × price in the window |
| `avg_basket_gbp` | `total_spend_gbp / frequency_invoices` |
| `distinct_products` | Distinct stock codes in the window |
| `tenure_days` | Days from the customer's first purchase in all history up to `as_of_date` |

### Generalizing the model code

`modeling.py` and `business_validation.py` hardcode `total_spend_usd` (baseline cut, profile
labels, high-value tail, spend tiers) and `_COUNT_COLUMNS`. Add `spend_column` (default
`total_spend_usd`) to `SegmentationConfig` and read it everywhere those names are used today.
With the defaults, the existing synthetic behavior and tests must not change.

### Measured validation

- Default `as_of_date` = 2011-08-31, so the 90-day outcome window (through 2011-11-29) fits
  inside the data, which ends 2011-12-09.
- Outcome = whether the customer bought again in the 90 days after `as_of_date`, written as the
  existing `user_id,outcome_value,outcome_date` CSV and run through `validate_business_outcome`
  with kind `measured`.
- The approval record is still a human sign-off. The script prints the evidence; Ravi approves.

### Databricks

Upload the cleaned parquet to a Unity Catalog volume in `workspace.segmentation_dev`, write it
to retail Bronze and Silver Delta tables, and run the job with the retail config. This is
separate from the synthetic `silver_events` table and job, and does not disturb them. Compute
is serverless only (classic clusters are rejected on this workspace).

### Tests

- The pandas retail builder on hand-made transactions: cancellations, a missing customer,
  purchases after `as_of_date` excluded, tenure using pre-window history.
- Spark parity for the retail builder, mirroring `test_spark_parity.py`.
- Outcome generation: only post-`as_of_date` data counts, and the window boundaries are exact.
- The existing suite still passes untouched (117 at last count).

## Builder's calls (decide in code, note in the README)

- Cancellations: excluded in v1. A later version may net returns against spend. The signed
  transform already supports negative spend.
- The exact non-product stock-code list.
- Whether the retail runner is a flag on `run.py` or its own entry point.
- Whether `tenure_days` uses the full pre-`as_of_date` history (as specified) or a capped one.
- Whether the Databricks retail run is the existing job with a parameter or a second job in
  `databricks.yml`. Either way it is a manual, one-off run for a fixed `as_of_date`. The data
  is historical and static, so the schedule stays paused and the correction horizon does not
  apply.

## Calls made in writing this (Claude's, check them)

- The cleaned parquet lives outside the repo at `~/Projects/data/online_retail_ii/`.
- The bot-traffic filter is clickstream-only and is not applied to retail data: a purchase
  ledger has no sessions to judge.
- 365-day lookback, `as_of_date` 2011-08-31 and a 90-day "bought again" outcome are starting
  defaults, chosen so the outcome window fits inside the data. They are config, not constants.

## Done means

- The retail run works locally and on Databricks, and the measured validation has run, whatever
  the result.
- README has an Online Retail II section with the cleaning audit, population size, the chosen
  model or its rejection reason, the validation result, and the CC BY 4.0 attribution.
- `NEXT_SESSION.md` no longer calls synthetic-only settled.
- Tests and ruff pass.
