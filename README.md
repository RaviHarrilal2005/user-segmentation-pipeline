# User segmentation pipeline

This is a governed **batch** segmentation project. It deliberately separates scalable event preparation from small-data modeling: use Delta/Spark for ingestion, data-quality checks, point-in-time feature snapshots, and publishing; use a single-node sklearn job for the per-user clustering population.

## Promotion contract

No candidate becomes a campaign-targetable segment merely for having a silhouette score. A KMeans candidate must pass the configured silhouette, bootstrap ARI, minimum-cluster-share, and maximum-cluster-share gates. It then requires an approved business validation result (for example, campaign lift or retention differentiation) before registry promotion. GMM is logged as a challenger, not co-published as a second ambiguous segment ID.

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
