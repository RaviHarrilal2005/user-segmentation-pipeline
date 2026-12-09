from datetime import date

import numpy as np
import pandas as pd
import pytest

from user_segmentation.config import SegmentationConfig
from user_segmentation.modeling import train_and_select


def _archetypes(n_per: int = 60, seed: int = 7) -> pd.DataFrame:
    """Three archetypes where spend alone cannot recover the structure.

    'Researchers' are heavy browsers who rarely buy, so they sit in the same spend
    band as 'Lurkers' but behave nothing like them.  A spend-quantile cut mixes the
    two; a model that uses the engagement features can separate them.  That gap is
    what justifies running a model at all.
    """
    rng = np.random.default_rng(seed)
    frames = []
    specs = {
        # lurkers and researchers deliberately share one spend distribution
        "lurker":     {"sessions": 2,  "duration": 25,  "clicks": 4,   "purchases": 0.3, "spend": 8,   "recency": 24},
        "researcher": {"sessions": 26, "duration": 420, "clicks": 180, "purchases": 0.3, "spend": 8,   "recency": 2},
        "buyer":      {"sessions": 9,  "duration": 150, "clicks": 45,  "purchases": 7.0, "spend": 900, "recency": 4},
    }
    for name, s in specs.items():
        frames.append(pd.DataFrame({
            "user_id": [f"{name}-{i}" for i in range(n_per)],
            "total_sessions": s["sessions"] * rng.lognormal(0, .12, n_per),
            "avg_session_duration_sec": s["duration"] * rng.lognormal(0, .12, n_per),
            "total_clicks": s["clicks"] * rng.lognormal(0, .12, n_per),
            "total_purchases": s["purchases"] * rng.lognormal(0, .45, n_per),
            "total_spend_usd": s["spend"] * rng.lognormal(0, .55, n_per),
            "recency_days": s["recency"] * rng.lognormal(0, .12, n_per),
        }))
    return pd.concat(frames, ignore_index=True)


def _config(**overrides) -> SegmentationConfig:
    base = {"as_of_date": date(2026, 2, 1), "k_values": (3,), "bootstrap_runs": 4,
            "min_cluster_share": .10, "max_cluster_share": .60, "min_stability_ari": .50}
    return SegmentationConfig(**{**base, **overrides})


def test_training_publishes_one_unambiguous_champion():
    result = train_and_select(_archetypes(), _config())
    assert result.production_eligible, result.rejection_reason
    assert set(result.assignments.columns) >= {
        "cluster_id", "segment_label", "model_algorithm", "segment_mapping_version",
    }
    assert "gmm_cluster_id" not in result.assignments
    # exactly one champion algorithm and one k reach the serving table
    assert result.assignments.model_algorithm.nunique() == 1
    assert result.assignments.model_k.nunique() == 1
    assert result.assignments.user_id.is_unique


def test_gmm_is_a_real_challenger_not_decoration():
    """GMM must be scored on the same terms KMeans is, and be able to win."""
    candidates = train_and_select(_archetypes(), _config()).candidates
    gmm = candidates[candidates.algorithm == "gmm"]
    assert not gmm.empty
    assert gmm.stability_ari.notna().all(), "GMM stability was never computed"
    assert gmm.passed_statistical_gates.any(), "GMM can never pass a gate; it is dead code"


def test_stability_reports_a_descriptive_interval_and_sample_size():
    candidates = train_and_select(_archetypes(), _config()).candidates
    assert (candidates.stability_pairs > 0).all()
    assert (candidates.stability_ari_spread_low <= candidates.stability_ari).all()
    assert (candidates.stability_ari <= candidates.stability_ari_spread_high).all()


def test_champion_must_beat_a_plain_spend_quantile_rule():
    """If the clusters are just spend bins, reject and ship the one-line rule."""
    rng = np.random.default_rng(3)
    n = 180
    tier = np.repeat([1.0, 10.0, 100.0], n // 3)
    spend_only = pd.DataFrame({
        "user_id": [f"u{i}" for i in range(n)],
        "total_sessions": tier * rng.lognormal(0, .1, n),
        "avg_session_duration_sec": tier * rng.lognormal(0, .1, n),
        "total_clicks": tier * rng.lognormal(0, .1, n),
        "total_purchases": tier * rng.lognormal(0, .1, n),
        "total_spend_usd": tier * rng.lognormal(0, .1, n),
        "recency_days": (200 / tier) * rng.lognormal(0, .1, n),
    })
    result = train_and_select(spend_only, _config())
    assert not result.production_eligible
    assert "quantile" in result.rejection_reason


def test_labels_are_reachable_at_k3_and_not_all_identical():
    result = train_and_select(_archetypes(), _config())
    labels = set(result.assignments.segment_label)
    assert len(labels) > 1, f"every cluster collapsed to one label: {labels}"


def test_rejects_duplicate_user_rows():
    frame = _archetypes()
    with pytest.raises(ValueError, match="duplicate user_id"):
        train_and_select(pd.concat([frame, frame], ignore_index=True), _config())


def test_rejects_impossible_negative_counts():
    frame = _archetypes()
    frame.loc[0, "recency_days"] = -1
    with pytest.raises(ValueError, match="negative"):
        train_and_select(frame, _config())


def test_refunds_stay_distinguishable_from_zero_spend():
    """Signed log1p must not collapse a chargeback onto a non-spender."""
    from user_segmentation.modeling import SignedLog1p
    out = SignedLog1p().fit_transform(np.array([[-250.0], [0.0], [250.0]]))
    assert out[0, 0] < out[1, 0] < out[2, 0]


def test_each_algorithm_picks_its_k_on_its_own_criterion():
    """GMM must not be judged on silhouette, which KMeans optimises by construction."""
    candidates = train_and_select(_archetypes(), _config(k_values=(3, 4))).candidates
    assert set(candidates.selection_criterion) == {"silhouette", "bic"}
    for algorithm, criterion, ascending in (("kmeans", "silhouette", False), ("gmm", "bic", True)):
        pool = candidates[(candidates.algorithm == algorithm) & candidates.passed_statistical_gates]
        if pool.empty:
            continue
        finalist = pool[pool.algorithm_finalist]
        assert len(finalist) == 1
        best = pool.sort_values(criterion, ascending=ascending).iloc[0]
        assert finalist.iloc[0].k == best.k


def test_champion_is_chosen_between_finalists_on_neutral_ground():
    result = train_and_select(_archetypes(), _config(k_values=(3, 4)))
    assert result.production_eligible, result.rejection_reason
    finalists = result.candidates[result.candidates.algorithm_finalist]
    champion = finalists.sort_values(
        ["stability_ari", "ari_vs_spend_quantile"], ascending=[False, True]
    ).iloc[0]
    assert result.assignments.model_algorithm.iloc[0] == champion.algorithm
    assert result.assignments.model_k.iloc[0] == champion.k


def test_high_value_tail_is_flagged_alongside_the_cluster():
    """The log transform flattens whales on purpose; targeting still needs to find them."""
    result = train_and_select(_archetypes(), _config(high_value_percentile=0.90))
    assignments = result.assignments
    assert assignments.high_value_tail.sum() > 0
    assert assignments.high_value_tail.sum() < len(assignments) * 0.2
    threshold = assignments.high_value_threshold_usd.iloc[0]
    flagged = _archetypes().set_index("user_id").loc[
        assignments[assignments.high_value_tail].user_id, "total_spend_usd"
    ]
    assert (flagged >= threshold).all()


def test_stability_resamples_use_the_production_fitting_budget():
    """The stability estimate must describe the estimator that actually ships.

    A cheaper resample fit does not degrade the two algorithms equally -- KMeans
    depends far more on restarts than GMM -- so it biases the algorithm-neutral
    tiebreak rather than just adding noise. This asserts the budget, not the score,
    because the score is data-dependent and the invariant is not.
    """
    from user_segmentation.modeling import _fit, n_init_for

    config = SegmentationConfig(as_of_date=date(2026, 2, 1))
    rng = np.random.default_rng(0)
    Z = np.vstack([rng.normal(loc, 0.4, size=(60, 3)) for loc in (-3.0, 0.0, 3.0)])

    for algorithm, expected in (("kmeans", config.kmeans_n_init), ("gmm", config.gmm_n_init)):
        assert n_init_for(algorithm, config) == expected
        model = _fit(algorithm, 3, config.random_state, Z, n_init_for(algorithm, config))
        assert model.n_init == expected, (
            f"{algorithm} fit used n_init={model.n_init}, not the configured {expected}"
        )


def test_the_reported_stability_interval_is_not_called_a_confidence_interval():
    """Pair scores share fits and held-out rows, so the bounds have no coverage."""
    from user_segmentation.modeling import StabilityEstimate

    assert set(StabilityEstimate.__dataclass_fields__) == {
        "mean", "spread_low", "spread_high", "pairs",
    }
    assert "not a confidence interval" in " ".join(
        StabilityEstimate.__doc__.lower().split()
    )


def test_the_input_example_describes_what_the_champion_accepts():
    """It must survive `model.predict` unchanged, or it documents nothing.

    The example exists to be turned into an MLflow signature, and a signature the
    model cannot honour is worse than none: it would advertise an input contract that
    fails the first time someone loads the champion and takes it at its word.
    """
    frame = _archetypes()
    # A genuinely integral count column, which the generated frame does not otherwise
    # have. The model is fitted on `to_numpy(dtype=float)`, so an example that kept
    # this as `long` would describe an input the champion has never been given.
    frame["total_clicks"] = frame["total_clicks"].round().astype("int64")
    result = train_and_select(frame, _config())
    example = result.input_example
    assert list(example.columns) == list(_config().feature_columns)
    assert (example.dtypes == np.float64).all()
    assert len(result.model.predict(example)) == len(example)


def test_the_input_example_does_not_depend_on_row_order():
    """The features frame reaches the model from `toPandas()`, which does not order.

    A positional slice would put a different example in each run's artifact for the
    same data, so this asserts the property that ruled one out.
    """
    frame = _archetypes()
    shuffled = frame.iloc[::-1].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        train_and_select(frame, _config()).input_example,
        train_and_select(shuffled, _config()).input_example,
    )


def test_train_and_select_uses_configured_spend_column():
    """A feature set whose spend column has another name (retail: GBP) must model the same."""
    baseline = train_and_select(_archetypes(), _config())
    renamed = _archetypes().rename(columns={"total_spend_usd": "spend_x"})
    columns = tuple("spend_x" if c == "total_spend_usd" else c for c in _config().feature_columns)
    result = train_and_select(renamed, _config(feature_columns=columns, spend_column="spend_x"))
    assert result.production_eligible, result.rejection_reason
    assert result.assignments.model_algorithm.iloc[0] == baseline.assignments.model_algorithm.iloc[0]
    assert result.assignments.model_k.iloc[0] == baseline.assignments.model_k.iloc[0]
    assert list(result.assignments.segment_label) == list(baseline.assignments.segment_label)
