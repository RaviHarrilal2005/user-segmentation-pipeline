from dataclasses import dataclass, field
from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import SegmentationConfig

# Bump when the label vocabulary or its thresholds change, so a stored segment_label
# can always be traced back to the rule that produced it.
SEGMENT_MAPPING_VERSION = "2026.02-quantile-grid"

# Each algorithm picks its own k on the criterion appropriate to it, then the two
# finalists meet on algorithm-neutral ground.  Ranking every candidate by silhouette
# would hand the championship to KMeans by construction: silhouette rewards compact
# Euclidean partitions, which is what KMeans optimises and GMM does not.
_ALGORITHM_CRITERION: dict[str, tuple[str, bool]] = {
    "kmeans": ("silhouette", False),  # higher is better
    "gmm": ("bic", True),             # lower is better
}

class SignedLog1p(BaseEstimator, TransformerMixin):
    """sign(x) * log1p(|x|).

    Plain log1p forced a `.clip(lower=0)` upstream, which silently mapped a refunded
    whale onto a zero-spend lurker.  The signed form compresses the heavy tail while
    keeping chargebacks on the opposite side of zero from revenue.
    """

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.sign(X) * np.log1p(np.abs(X))


@dataclass
class CandidateScore:
    algorithm: str
    k: int
    silhouette: float
    inertia: float | None
    bic: float | None
    stability_ari: float
    stability_ari_spread_low: float
    stability_ari_spread_high: float
    stability_pairs: int
    smallest_cluster_share: float
    largest_cluster_share: float
    ari_vs_spend_quantile: float
    passed_statistical_gates: bool
    gate_failures: str


@dataclass(frozen=True)
class StabilityEstimate:
    """Point estimate and observed spread of the pairwise held-out ARI scores.

    The bounds are the 2.5th and 97.5th percentiles of the pair scores, NOT a
    confidence interval: the pairs share fits and held-out rows, so they are far from
    independent and the interval has no coverage guarantee.  It is named for what it
    is so a reader does not quote it as one.
    """

    mean: float
    spread_low: float
    spread_high: float
    pairs: int


@dataclass
class SegmentationRun:
    model: Pipeline
    candidates: pd.DataFrame
    assignments: pd.DataFrame
    production_eligible: bool
    rejection_reason: str | None
    segment_mapping_version: str = SEGMENT_MAPPING_VERSION
    # Where candidate evaluation spent its time, so the next person profiling a slow
    # run reads a measurement from the driver that ran it rather than extrapolating
    # from a laptop. Model selection was 945s of a 1061s Databricks run while the
    # same grid takes about 62s locally, so the split matters and the machine does.
    phase_seconds: dict[str, float] = field(default_factory=dict)
    # A few rows in the shape `model.predict` accepts, for the tracking layer to turn
    # into an MLflow signature. Empty when there is no champion to describe: the two
    # rejection paths below return a pipeline that is never logged.
    input_example: pd.DataFrame = field(default_factory=pd.DataFrame)


# Spanning the input range rather than the first rows of the frame, for three reasons.
# The frame arrives from `toPandas()` and Spark does not guarantee row order, so a
# positional slice would put a different example in the artifact on every run of the
# same data. `quantile` returns float64 for every column, which is what the model was
# actually fitted on -- raw rows would advertise the integer count columns as `long` and
# make the signature describe an input the champion has never seen. And a quantile row
# is a composite rather than any single row of the frame, so the artifact carries a
# description of the input distribution and not a copy of anyone's record.
_INPUT_EXAMPLE_QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)


def _input_example(clean: pd.DataFrame, feature_columns: tuple[str, ...]) -> pd.DataFrame:
    """Rows in the shape the champion accepts, for the model signature."""
    example = clean.loc[:, list(feature_columns)].quantile(list(_INPUT_EXAMPLE_QUANTILES))
    return example.astype(float).reset_index(drop=True)


def _preprocessor() -> Pipeline:
    return Pipeline([("signed_log1p", SignedLog1p()), ("scale", StandardScaler())])


def n_init_for(algorithm: str, config: SegmentationConfig) -> int:
    """The restart budget for one algorithm. The single source for every fit."""
    return config.kmeans_n_init if algorithm == "kmeans" else config.gmm_n_init


def _fit(algorithm: str, k: int, seed: int, Z: np.ndarray, n_init: int):
    """Fit one candidate.

    `n_init` is required rather than defaulted so no call site can quietly fit with a
    different restart budget than the model that ships.  A previous version gave the
    stability resamples `n_init=1`: on this data that cost KMeans 0.19-0.21 ARI at
    k=6..10 while barely moving GMM, which biased the algorithm-neutral tiebreak
    toward GMM by construction -- the same class of defect, in the opposite
    direction, that ranking every candidate on silhouette used to cause.  It bought
    about two seconds per candidate.
    """
    if algorithm == "kmeans":
        return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(Z)
    return GaussianMixture(n_components=k, n_init=n_init, random_state=seed).fit(Z)


def _predict(model, Z: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(Z))


def _stability_ari(
    X: np.ndarray, algorithm: str, k: int, seed: int, runs: int, n_init: int
) -> StabilityEstimate:
    """Repeated subsampling with common-held-out scoring.

    Each fit sees a random half and is scored only on rows it did not see.  Two fits
    are compared on the intersection of their held-out sets, ~25% of the population.
    The halves are NOT disjoint from each other -- independently drawn halves overlap
    by about 25% of rows -- so this is a subsampling stability estimate, not a
    two-fold split.  It replaces bootstrap OOB, whose paired held-out set is only
    ~13% and vanishes entirely on small snapshots.
    """
    rng = np.random.default_rng(seed)
    n = len(X)
    half = max(k * 5, n // 2)
    if half >= n:
        return StabilityEstimate(float("nan"), float("nan"), float("nan"), 0)
    fits: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(runs):
        rows = rng.choice(n, size=half, replace=False)
        held_out = np.setdiff1d(np.arange(n), rows, assume_unique=False)
        model = _fit(algorithm, k, int(rng.integers(2**31 - 1)), X[rows], n_init)
        fits.append((_predict(model, X), held_out))
    scores = []
    for (labels_a, out_a), (labels_b, out_b) in combinations(fits, 2):
        common = np.intersect1d(out_a, out_b, assume_unique=True)
        if len(common) >= max(2 * k, 20):
            scores.append(adjusted_rand_score(labels_a[common], labels_b[common]))
    if not scores:
        return StabilityEstimate(float("nan"), float("nan"), float("nan"), 0)
    values = np.asarray(scores, dtype=float)
    low, high = np.quantile(values, [0.025, 0.975])
    return StabilityEstimate(float(values.mean()), float(low), float(high), len(values))


def _spend_quantile_baseline(spend: pd.Series, k: int) -> np.ndarray:
    """The trivial rule the model has to beat: rank users by spend, cut into k bins."""
    ranked = spend.rank(method="first")
    return pd.qcut(ranked, k, labels=False, duplicates="drop").to_numpy()


def _label_profiles(
    assignments: pd.DataFrame, features: pd.DataFrame, spend_column: str = "total_spend_usd"
) -> tuple[pd.Series, bool]:
    """Name clusters against POPULATION quantiles, not against each other.

    Ranking clusters among themselves made the vocabulary k-dependent: at k=3 the
    smallest possible percentile rank is 1/3, so a `<= 0.25` test could never fire and
    one whole branch was unreachable.  Population thresholds are fixed, so every label
    is reachable at every k and means the same thing across runs.
    """
    stats = assignments.join(features[[spend_column, "recency_days"]]).groupby("cluster_id").agg(
        spend=(spend_column, "median"), recency=("recency_days", "median")
    )
    spend_lo, spend_hi = features[spend_column].quantile([0.30, 0.70])
    rec_lo, rec_hi = features["recency_days"].quantile([0.30, 0.70])

    def tier(value: float, low: float, high: float, names: tuple[str, str, str]) -> str:
        if value <= low:
            return names[0]
        return names[2] if value >= high else names[1]

    labels = pd.Series(
        [
            f"{tier(r.spend, spend_lo, spend_hi, ('Low-spend', 'Mid-spend', 'High-spend'))} / "
            f"{tier(r.recency, rec_lo, rec_hi, ('Active', 'Lapsing', 'Dormant'))}"
            for r in stats.itertuples()
        ],
        index=stats.index,
        dtype="object",
    )
    degenerate = labels.nunique() == 1 and len(labels) > 1
    # BI joins on segment_label, so two clusters sharing a name must stay separable.
    if labels.duplicated().any():
        order = stats["spend"].rank(method="first").astype(int)
        dupes = labels[labels.duplicated(keep=False)].index
        labels.loc[dupes] = [f"{labels[i]} (tier {order[i]})" for i in dupes]
    return assignments["cluster_id"].map(labels), degenerate


def _validate(features: pd.DataFrame, config: SegmentationConfig) -> pd.DataFrame:
    required = {"user_id", *config.feature_columns}
    missing = required - set(features.columns)
    if missing:
        raise ValueError(f"Feature snapshot is missing: {sorted(missing)}")
    clean = features.dropna(subset=list(config.feature_columns)).copy()
    if clean["user_id"].duplicated().any():
        dupes = int(clean["user_id"].duplicated().sum())
        raise ValueError(f"Feature snapshot has {dupes} duplicate user_id rows; it is not a snapshot")
    # Every feature but spend is a count, duration or day difference; spend alone may be
    # negative (refunds), which SignedLog1p keeps on its own side of zero.
    for column in (c for c in config.feature_columns if c != config.spend_column):
        if (clean[column] < 0).any():
            bad = int((clean[column] < 0).sum())
            raise ValueError(f"{column} has {bad} negative values, which is not physically possible")
    if len(clean) < max(config.k_values) * 10:
        raise ValueError("Insufficient users for requested candidate cluster counts")
    return clean.reset_index(drop=True)


def train_and_select(features: pd.DataFrame, config: SegmentationConfig) -> SegmentationRun:
    """Evaluate KMeans and GMM on equal terms; publish exactly one named champion."""
    clean = _validate(features, config)
    X = clean.loc[:, list(config.feature_columns)].to_numpy(dtype=float)
    prep = _preprocessor().fit(X)
    Z = prep.transform(X)
    sample = min(20_000, len(Z))

    scores: list[CandidateScore] = []
    fits: dict[tuple[str, int], object] = {}
    phase_seconds: dict[str, float] = {"fit": 0.0, "stability": 0.0, "silhouette": 0.0}
    for algorithm in config.algorithms:
        for k in config.k_values:
            mark = perf_counter()
            model = _fit(algorithm, k, config.random_state, Z, n_init_for(algorithm, config))
            labels = getattr(model, "labels_", None)
            labels = np.asarray(labels) if labels is not None else _predict(model, Z)
            phase_seconds["fit"] += perf_counter() - mark
            shares = np.bincount(labels, minlength=k) / len(labels)

            mark = perf_counter()
            stability = _stability_ari(
                Z, algorithm, k, config.random_state + k, config.bootstrap_runs,
                n_init_for(algorithm, config),
            )
            phase_seconds["stability"] += perf_counter() - mark
            ari = stability.mean

            mark = perf_counter()
            sil = float(silhouette_score(Z, labels, sample_size=sample, random_state=config.random_state))
            phase_seconds["silhouette"] += perf_counter() - mark

            baseline = _spend_quantile_baseline(clean[config.spend_column], k)
            baseline_ari = float(adjusted_rand_score(labels, baseline))

            failures = []
            if sil < config.min_silhouette:
                failures.append(f"silhouette {sil:.3f} < {config.min_silhouette}")
            if not (ari >= config.min_stability_ari):
                failures.append(f"stability_ari {ari:.3f} < {config.min_stability_ari}")
            if shares.min() < config.min_cluster_share:
                failures.append(f"smallest cluster {shares.min():.3f} < {config.min_cluster_share}")
            if shares.max() > config.max_cluster_share:
                failures.append(f"largest cluster {shares.max():.3f} > {config.max_cluster_share}")
            if baseline_ari > config.max_baseline_ari:
                failures.append(
                    f"ARI {baseline_ari:.3f} vs spend quantiles > {config.max_baseline_ari}; "
                    "ship the quantile rule instead"
                )
            scores.append(CandidateScore(
                algorithm, k, sil,
                float(model.inertia_) if hasattr(model, "inertia_") else None,
                float(model.bic(Z)) if hasattr(model, "bic") else None,
                ari, stability.spread_low, stability.spread_high, stability.pairs,
                float(shares.min()), float(shares.max()), baseline_ari,
                not failures, "; ".join(failures),
            ))
            fits[(algorithm, k)] = model

    candidate_frame = pd.DataFrame([s.__dict__ for s in scores])
    candidate_frame["selection_criterion"] = candidate_frame["algorithm"].map(
        lambda a: _ALGORITHM_CRITERION[a][0]
    )
    candidate_frame["algorithm_finalist"] = False
    finalists = []
    for algorithm in config.algorithms:
        pool = candidate_frame[
            (candidate_frame.algorithm == algorithm) & candidate_frame.passed_statistical_gates
        ]
        if pool.empty:
            continue
        column, ascending = _ALGORITHM_CRITERION[algorithm]
        best = pool.sort_values(column, ascending=ascending).index[0]
        candidate_frame.loc[best, "algorithm_finalist"] = True
        finalists.append(best)
    # Stability and agreement-with-baseline are both label-based and permutation
    # invariant, so neither favours a cluster shape.
    allowed = candidate_frame.loc[finalists].sort_values(
        ["stability_ari", "ari_vs_spend_quantile"], ascending=[False, True]
    )
    if allowed.empty:
        reason = "No candidate passed the statistical gates. Closest: " + (
            candidate_frame.sort_values("silhouette", ascending=False).iloc[0].gate_failures
        )
        return SegmentationRun(Pipeline([("preprocess", prep)]), candidate_frame,
                               pd.DataFrame(), False, reason,
                               phase_seconds=phase_seconds)

    chosen = allowed.iloc[0]
    model = fits[(chosen.algorithm, int(chosen.k))]
    labels = getattr(model, "labels_", None)
    labels = np.asarray(labels) if labels is not None else _predict(model, Z)
    assignments = pd.DataFrame({"user_id": clean["user_id"].to_numpy(), "cluster_id": labels})
    segment_label, degenerate = _label_profiles(assignments, clean, config.spend_column)
    if degenerate:
        return SegmentationRun(
            Pipeline([("preprocess", prep), ("cluster", model)]), candidate_frame,
            pd.DataFrame(), False,
            "Every cluster lands in one spend/recency cell: the split carries no business meaning.",
            phase_seconds=phase_seconds,
        )
    assignments["segment_label"] = segment_label
    # An explicit tail flag, carried alongside the cluster rather than inside it.
    # Compressing spend keeps whales from dominating the geometry, which is correct
    # for clustering and wrong for targeting; the flag restores what the transform
    # deliberately flattened, without letting it distort the segmentation.
    tail_threshold = float(clean[config.spend_column].quantile(config.high_value_percentile))
    assignments["high_value_tail"] = (
        clean[config.spend_column].to_numpy() >= tail_threshold
    )
    assignments["high_value_threshold_usd"] = tail_threshold
    assignments["model_algorithm"] = chosen.algorithm
    assignments["model_k"] = int(chosen.k)
    assignments["segment_mapping_version"] = SEGMENT_MAPPING_VERSION
    assignments["as_of_date"] = config.as_of_date.isoformat()
    return SegmentationRun(Pipeline([("preprocess", prep), ("cluster", model)]),
                           candidate_frame, assignments, True, None,
                           phase_seconds=phase_seconds,
                           input_example=_input_example(clean, config.feature_columns))
