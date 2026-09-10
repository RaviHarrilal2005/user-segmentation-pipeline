"""Publication must survive the failure modes the parquet reference cannot.

Each test names a crash point or a race and asserts what a campaign reader sees.
"""

from dataclasses import replace
from datetime import date, datetime, timezone

import pandas as pd
import pytest

pytest.importorskip("pyspark")
from pyspark.sql import functions as F

from user_segmentation.config import BusinessOutcomeApproval, SegmentationConfig
from user_segmentation.databricks.provenance import RunProvenance
from user_segmentation.databricks.publish_delta import (
    TablePaths,
    latest_complete_run,
    publish_run,
    read_current,
    rebuild_current,
    withdraw_run,
)


def _provenance(**kw) -> RunProvenance:
    base = {
        "config": SegmentationConfig(
            as_of_date=date(2026, 2, 1),
            business_outcome_approval=BusinessOutcomeApproval(
                validation_id="validation-123", outcome_metric="retention_lift",
                approved_by="analytics-owner", approved_at=date(2026, 2, 1),
                evidence_uri="https://example.invalid/validation-123",
                validation_kind="synthetic",
            ),
        ),
        "source_table": "main.seg.silver_events",
        "source_delta_version": 7,
        "events_excluded": 12,
        "users_excluded": 1,
    }
    return RunProvenance.build(**{**base, **kw})


def _paths(tmp_path) -> TablePaths:
    return TablePaths(
        history=str(tmp_path / "segment_history"),
        manifest=str(tmp_path / "segment_run_manifest"),
        current=str(tmp_path / "current_segments"),
    )


def _assignments(spark, as_of: str, labels: list[str], k: int = 3):
    return spark.createDataFrame(pd.DataFrame({
        "user_id": ["u1", "u2"], "cluster_id": [0, 1], "segment_label": labels,
        "model_algorithm": ["kmeans"] * 2, "model_k": [k] * 2,
        "segment_mapping_version": ["2026.02-quantile-grid"] * 2, "as_of_date": [as_of] * 2,
    }))


def test_serving_table_holds_one_row_per_user_after_repeated_runs(spark, tmp_path):
    paths = _paths(tmp_path)
    publish_run(spark, _assignments(spark, "2026-02-01", ["High", "Low"]), paths, "r1", "snap1", _provenance())
    publish_run(spark, _assignments(spark, "2026-02-02", ["Low", "High"]), paths, "r2", "snap2", _provenance())

    served = read_current(spark, paths).toPandas()
    assert len(served) == 2
    assert served.user_id.is_unique
    assert set(served.as_of_date) == {"2026-02-02"}
    assert served.loc[served.user_id == "u1", "segment_label"].item() == "Low"
    # history keeps both runs, so segment migration stays measurable
    assert spark.read.format("delta").load(paths.history).count() == 4


def test_a_late_historical_backfill_cannot_replace_the_newest_serving_date(spark, tmp_path):
    paths = _paths(tmp_path)
    publish_run(spark, _assignments(spark, "2026-02-02", ["High", "Low"]), paths,
                "current", "snap-current", _provenance())
    # This is deliberately published after the newer cohort, as a correction job is.
    publish_run(spark, _assignments(spark, "2026-02-01", ["Corrected", "Corrected"]), paths,
                "backfill", "snap-backfill", _provenance())

    served = read_current(spark, paths).toPandas()
    assert set(served.run_id) == {"current"}
    assert set(served.as_of_date) == {"2026-02-02"}


def test_a_run_that_dies_before_its_commit_is_never_served(spark, tmp_path):
    """Crash between the history append and the manifest append."""
    paths = _paths(tmp_path)
    publish_run(spark, _assignments(spark, "2026-02-01", ["High", "Low"]), paths, "r1", "snap1", _provenance())

    # simulate the partial run: history rows land, the commit never does
    (_assignments(spark, "2026-02-02", ["WRONG", "WRONG"])
     .withColumn("run_id", F.lit("r2-partial"))
     .withColumn("feature_snapshot_id", F.lit("snap2"))
     .withColumn("published_at", F.lit(datetime.now(tz=timezone.utc)).cast("timestamp"))
     .write.format("delta").mode("append").save(paths.history))

    assert latest_complete_run(spark, paths) == "r1"
    served = read_current(spark, paths).toPandas()
    assert "WRONG" not in set(served.segment_label)
    assert set(served.as_of_date) == {"2026-02-01"}

    # and the orphan rows are still visible for debugging
    assert spark.read.format("delta").load(paths.history).count() == 4


def test_rebuild_after_a_crash_past_the_commit_point_is_idempotent(spark, tmp_path):
    """Crash between the manifest append and the serving refresh."""
    paths = _paths(tmp_path)
    publish_run(spark, _assignments(spark, "2026-02-01", ["High", "Low"]), paths, "r1", "snap1", _provenance())
    publish_run(spark, _assignments(spark, "2026-02-02", ["Low", "High"]), paths, "r2", "snap2", _provenance())

    before = read_current(spark, paths).toPandas().sort_values("user_id").reset_index(drop=True)
    for _ in range(3):
        assert rebuild_current(spark, paths) == "r2"
    after = read_current(spark, paths).toPandas().sort_values("user_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(before, after)


def test_concurrent_appends_do_not_lose_a_run(spark, tmp_path):
    """The parquet reference read-concatenates-replaces; Delta appends are ACID."""
    from concurrent.futures import ThreadPoolExecutor

    paths = _paths(tmp_path)
    publish_run(spark, _assignments(spark, "2026-02-01", ["High", "Low"]), paths, "r0", "snap0", _provenance())

    def append(tag: str) -> None:
        (_assignments(spark, f"2026-02-{tag}", ["A", "B"])
         .withColumn("run_id", F.lit(f"r{tag}"))
         .withColumn("feature_snapshot_id", F.lit(f"snap{tag}"))
         .withColumn("published_at", F.lit(datetime.now(tz=timezone.utc)).cast("timestamp"))
         .write.format("delta").mode("append").save(paths.history))

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(append, ["10", "11", "12", "13"]))

    history = spark.read.format("delta").load(paths.history).toPandas()
    assert set(history.run_id) == {"r0", "r10", "r11", "r12", "r13"}
    assert len(history) == 10


def test_refuses_duplicate_users_and_empty_runs(spark, tmp_path):
    paths = _paths(tmp_path)
    doubled = _assignments(spark, "2026-02-01", ["High", "Low"]).union(
        _assignments(spark, "2026-02-01", ["High", "Low"])
    )
    with pytest.raises(ValueError, match="duplicate user_id"):
        publish_run(spark, doubled, paths, "r1", "snap1", _provenance())
    empty = _assignments(spark, "2026-02-01", ["High", "Low"]).where(F.lit(False))
    with pytest.raises(ValueError, match="empty"):
        publish_run(spark, empty, paths, "r2", "snap2", _provenance())


def test_manifest_binds_full_provenance_not_just_a_delta_version(spark, tmp_path):
    """A Delta version is meaningless without the table, code, and config behind it."""
    paths = _paths(tmp_path)
    publish_run(spark, _assignments(spark, "2026-02-01", ["High", "Low"]), paths,
                "r1", "snap1", _provenance())
    manifest = spark.read.format("delta").load(paths.manifest).toPandas().iloc[0]
    assert manifest.source_table == "main.seg.silver_events"
    assert manifest.source_delta_version == 7
    assert manifest.feature_columns.startswith("total_sessions")
    assert manifest.bot_filter_version and manifest.event_schema_version
    assert manifest.events_excluded_by_bot_filter == 12
    assert manifest.business_validation_id == "validation-123"
    assert manifest.business_evidence_uri.endswith("validation-123")
    # Its own column, so "what were these outcomes" is answerable by reading the
    # manifest rather than by parsing a prefix back out of the id and trusting it.
    assert manifest.business_validation_kind == "synthetic"
    assert manifest.code_version, "build identity was not recorded"
    assert len(manifest.config_digest) == 16


def test_a_committed_run_id_cannot_be_republished(spark, tmp_path):
    """run_id is the idempotency key, so a retry is safe to issue."""
    paths = _paths(tmp_path)
    publish_run(spark, _assignments(spark, "2026-02-01", ["High", "Low"]), paths,
                "r1", "snap1", _provenance())
    with pytest.raises(ValueError, match="already committed"):
        publish_run(spark, _assignments(spark, "2026-02-02", ["Low", "High"]), paths,
                    "r1", "snap1", _provenance())
    served = read_current(spark, paths).toPandas()
    assert set(served.as_of_date) == {"2026-02-01"}


def test_serving_is_a_whole_run_not_each_users_latest_row(spark, tmp_path):
    """A run that drops users must not leave their stale assignments behind."""
    paths = _paths(tmp_path)
    publish_run(spark, _assignments(spark, "2026-02-01", ["High", "Low"]), paths,
                "r1", "snap1", _provenance())
    # the next run legitimately covers only u1 (u2 churned out of the window)
    shrunk = _assignments(spark, "2026-02-02", ["Low", "High"]).where(F.col("user_id") == "u1")
    publish_run(spark, shrunk, paths, "r2", "snap2", _provenance())

    served = read_current(spark, paths).toPandas()
    assert set(served.user_id) == {"u1"}, "a stale cohort leaked into serving"
    assert set(served.run_id) == {"r2"}


def test_a_published_run_can_be_withdrawn_and_serving_falls_back(spark, tmp_path):
    """A run could reach the manifest but never leave it, so anything published was
    servable forever -- including a run made to measure something rather than to serve
    anyone. Withdrawal must be append-only: the fact that it WAS served is what an
    audit needs, so the history rows and the original manifest entry both survive."""
    paths = _paths(tmp_path)
    publish_run(spark, _assignments(spark, "2026-02-01", ["High", "Low"]), paths,
                "good", "snap-good", _provenance())
    publish_run(spark, _assignments(spark, "2026-02-02", ["Probe", "Probe"]), paths,
                "probe", "snap-probe", _provenance())
    assert latest_complete_run(spark, paths) == "probe"

    fallback = withdraw_run(spark, paths, "probe", "runtime measurement, not a campaign")
    assert fallback == "good"
    served = read_current(spark, paths).toPandas()
    assert set(served.run_id) == {"good"}
    assert set(served.as_of_date) == {"2026-02-01"}

    # nothing was deleted: both runs keep their history, and the manifest keeps both
    # the original publication and the withdrawal
    history = spark.read.format("delta").load(paths.history).toPandas()
    assert set(history.run_id) == {"good", "probe"}
    manifest = spark.read.format("delta").load(paths.manifest).toPandas()
    assert len(manifest[manifest.run_id == "probe"]) == 2
    assert "runtime measurement" in manifest[manifest.status == "withdrawn"].artifact_uri.item()


def test_withdrawing_twice_is_idempotent_and_a_reason_is_required(spark, tmp_path):
    paths = _paths(tmp_path)
    publish_run(spark, _assignments(spark, "2026-02-01", ["High", "Low"]), paths,
                "good", "snap-good", _provenance())
    publish_run(spark, _assignments(spark, "2026-02-02", ["Probe", "Probe"]), paths,
                "probe", "snap-probe", _provenance())

    with pytest.raises(ValueError, match="must record why"):
        withdraw_run(spark, paths, "probe", "   ")
    with pytest.raises(ValueError, match="not in the manifest"):
        withdraw_run(spark, paths, "never-published", "typo")

    assert withdraw_run(spark, paths, "probe", "probe run") == "good"
    assert withdraw_run(spark, paths, "probe", "probe run") == "good"
    assert read_current(spark, paths).toPandas().run_id.unique().tolist() == ["good"]


def test_withdrawing_the_only_run_leaves_nothing_servable(spark, tmp_path):
    paths = _paths(tmp_path)
    publish_run(spark, _assignments(spark, "2026-02-01", ["High", "Low"]), paths,
                "only", "snap", _provenance())
    assert withdraw_run(spark, paths, "only", "published in error") is None
    assert latest_complete_run(spark, paths) is None


def test_a_manifest_written_before_a_column_existed_is_migrated_on_the_next_publish(
    spark, tmp_path
):
    """The deployed manifest predates `business_validation_kind` by eight rows.

    Every other manifest test starts from an empty path, so the table is created with
    whatever schema this build writes and the migration branch never runs — which is
    exactly the branch that will run against the real workspace on the next publish.
    This builds the old shape first, then publishes into it.
    """
    paths = _paths(tmp_path)
    publish_run(spark, _assignments(spark, "2026-02-01", ["High", "Low"]), paths,
                "r1", "snap1", _provenance())

    # Drop the column to recreate a manifest written by the previous build.
    legacy = (
        spark.read.format("delta").load(paths.manifest).drop("business_validation_kind")
    )
    legacy.write.format("delta").mode("overwrite").option(
        "overwriteSchema", "true"
    ).save(paths.manifest)
    assert "business_validation_kind" not in spark.read.format("delta").load(
        paths.manifest
    ).columns

    publish_run(spark, _assignments(spark, "2026-02-02", ["Low", "High"]), paths,
                "r2", "snap2", _provenance())

    manifest = spark.read.format("delta").load(paths.manifest).toPandas()
    assert "business_validation_kind" in manifest.columns
    by_run = dict(zip(manifest.run_id, manifest.business_validation_kind))
    assert by_run["r2"] == "synthetic"
    # The pre-migration row reads NULL rather than being backfilled with a guess:
    # nothing recorded what that run was validated against, and inventing an answer
    # would be worse than the gap it leaves.
    assert pd.isna(by_run["r1"])


def test_publication_refuses_a_run_that_does_not_say_what_it_was_validated_against(
    spark, tmp_path
):
    """`RunProvenance.build` writes an empty kind when there is no approval record.

    The job never reaches publication in that state, but the invariant is claimed of
    the manifest, so it is enforced where the manifest is written rather than only in
    the caller that usually writes it.
    """
    paths = _paths(tmp_path)
    unlabelled = replace(_provenance(), business_validation_kind="")
    with pytest.raises(ValueError, match="business_validation_kind"):
        publish_run(spark, _assignments(spark, "2026-02-01", ["High", "Low"]), paths,
                    "r1", "snap1", unlabelled)

    invented = replace(_provenance(), business_validation_kind="measured-ish")
    with pytest.raises(ValueError, match="business_validation_kind"):
        publish_run(spark, _assignments(spark, "2026-02-01", ["High", "Low"]), paths,
                    "r2", "snap2", invented)
