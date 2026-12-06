"""Regressions for the 2026-11-22 integrated audit, slice D (cluster quality).

M2  -- weighted DB, XB, PBM and Dunn obey the integer-weight expansion rule.
M3  -- tied medoid candidates: the documented first-in-row-order rule is pinned.
M4  -- the "cluster weight below one" ASW guard agrees with R at the boundary.
M5  -- wcFuzzyQuality AMS uses the weighted silhouette whether or not weights are given.
M6  -- a valid membership whose hard assignment has one cluster gives NaN AMS.
M7  -- db_index is NaN when no medoid separation is usable.
L2  -- integer labels in an object array are ordered as integers.
"""

from __future__ import annotations

import sys
import warnings

import numpy as np
import pytest

import weightedcluster as wc
from weightedcluster import quality as quality_module


def _tier(monkeypatch, tier: str) -> None:
    if tier in ("numba", "pure"):
        monkeypatch.setitem(sys.modules, "weightedcluster._wc_core", None)
    if tier == "pure":
        # As tests/test_backend_parity_contracts.py does: block the package's
        # Numba tier, not the numba library other modules already imported.
        monkeypatch.setitem(sys.modules, "weightedcluster._numba", None)


TIERS = ["compiled", "numba", "pure"]

X10 = np.array([0.0, 1.0, 2.5, 4.0, 10.0, 11.5, 13.0, 20.0, 21.0, 23.5])
LABELS10 = np.array([1, 1, 1, 1, 2, 2, 2, 3, 3, 3])
D10 = np.abs(X10[:, None] - X10[None, :])


def _expanded(weights):
    rows = np.repeat(np.arange(X10.size), np.asarray(weights, dtype=int))
    return D10[np.ix_(rows, rows)], LABELS10[rows]


# --------------------------------------------------------------------------- M2


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize(
    "weights",
    [
        [5, 1, 1, 2, 1, 3, 1, 2, 1, 1],
        [5, 1, 0, 2, 1, 3, 1, 2, 0, 1],
        [1] * 10,
    ],
    ids=["positive", "with-zeros", "unit"],
)
def test_m2_weighted_internal_indices_equal_integer_expansion(monkeypatch, tier, weights):
    _tier(monkeypatch, tier)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        weighted = wc.wcClusterQuality(D10, LABELS10, weights=np.asarray(weights, dtype=float))
        D_expanded, labels_expanded = _expanded(weights)
        expanded = wc.wcClusterQuality(D_expanded, labels_expanded)
    for stat in ("DB", "XB", "PBM", "Dunn"):
        assert weighted["stats"][stat] == pytest.approx(
            expanded["stats"][stat], rel=1e-12, abs=0.0
        ), stat


def test_m2_unit_weights_reproduce_the_unweighted_indices_exactly():
    plain = wc.compute_internal_indices(D10, LABELS10)
    unit = wc.compute_internal_indices(D10, LABELS10, weights=np.ones(10))
    assert plain == unit
    assert wc.dunn_index(D10, LABELS10) == wc.dunn_index(D10, LABELS10, weights=np.ones(10))


def test_m2_weights_change_db_like_the_report_case():
    # Report case: weights [5,1,1,1,1,5] change DB as the expanded data do.
    x = np.array([0.0, 1.0, 3.0, 7.0, 9.0, 10.0])
    D = np.abs(x[:, None] - x[None, :])
    labels = np.array([1, 1, 1, 2, 2, 2])
    weights = np.array([5.0, 1.0, 1.0, 1.0, 1.0, 5.0])
    rows = np.repeat(np.arange(6), weights.astype(int))
    expected = wc.db_index(D[np.ix_(rows, rows)], labels[rows])
    assert wc.compute_internal_indices(D, labels, weights=weights)["DB"] == pytest.approx(expected)
    assert expected != pytest.approx(wc.db_index(D, labels))


# --------------------------------------------------------------------------- M3


def test_m3_tied_medoid_candidates_take_the_first_in_row_order():
    # Every two-member cluster ties; the documented rule takes its first member.
    x = np.array([0.0, 2.0, 10.0, 11.0, 30.0, 34.0])
    D = np.abs(x[:, None] - x[None, :])
    labels = np.array([0, 0, 1, 1, 2, 2])
    medoids = [0, 2, 4]
    scatter = [np.mean(D[labels == c, m]) for c, m in enumerate(medoids)]
    ratios = [
        max((scatter[i] + scatter[j]) / D[medoids[i], medoids[j]] for j in range(3) if j != i)
        for i in range(3)
    ]
    assert wc.db_index(D, labels) == pytest.approx(np.mean(ratios), rel=1e-15)
    swapped = [1, 0, 3, 2, 5, 4]
    assert wc.db_index(D[np.ix_(swapped, swapped)], labels[swapped]) == pytest.approx(
        np.mean(
            [
                max(
                    (scatter[i] + scatter[j]) / D[[1, 3, 5][i], [1, 3, 5][j]]
                    for j in range(3)
                    if j != i
                )
                for i in range(3)
            ]
        ),
        rel=1e-15,
    )
    doc = (quality_module.compute_internal_indices.__doc__ or "").lower()
    assert "first" in doc and "row order" in doc


# --------------------------------------------------------------------------- M5 / M6


def test_m5_fuzzy_ams_uses_the_weighted_silhouette_without_weights():
    x = np.array([0.0, 0.5, 1.0, 5.0, 5.5, 9.0])
    D = np.abs(x[:, None] - x[None, :])
    U = np.array([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4], [0.3, 0.7], [0.2, 0.8], [0.45, 0.55]])
    plain = wc.wcFuzzyQuality(D, U)["stats"]["AMS"]
    unit = wc.wcFuzzyQuality(D, U, weights=np.ones(6))["stats"]["AMS"]
    assert plain == unit


def test_m6_one_hard_cluster_gives_nan_ams_not_an_exception():
    x = np.array([0.0, 1.0, 2.0])
    D = np.abs(x[:, None] - x[None, :])
    U = np.array([[0.6, 0.4], [0.7, 0.3], [0.55, 0.45]])
    stats = wc.wcFuzzyQuality(D, U)["stats"]
    assert np.isnan(stats["AMS"])
    assert np.isfinite(stats["FPC"])


# --------------------------------------------------------------------------- M7


@pytest.mark.parametrize(
    "x, expected",
    [
        ([0.0, 0.0, 0.0, 0.0], float("nan")),
        ([0.0, 1.0, 0.0, 2.0], float("nan")),
        ([0.0, 0.0, 3.0, 3.0], 0.0),
        ([0.0, 1.0, 4.0, 6.0], 0.375),
    ],
    ids=["all-zero", "zero-separation", "separated-zero-scatter", "ordinary"],
)
def test_m7_db_index_is_nan_without_usable_separation(x, expected):
    x = np.asarray(x)
    D = np.abs(x[:, None] - x[None, :])
    labels = np.array([0, 0, 1, 1])
    observed = wc.db_index(D, labels)
    if np.isnan(expected):
        assert np.isnan(observed)
    else:
        assert observed == pytest.approx(expected)


# --------------------------------------------------------------------------- L2


def test_l2_object_integer_labels_are_ordered_as_integers():
    x = np.array([0.0, 0.2, 5.0, 5.3, 9.0, 9.4, 20.0, 20.1])
    D = np.abs(x[:, None] - x[None, :])
    integer_labels = np.array([1, 1, 10, 10, 2, 2, 3, 3])
    object_labels = integer_labels.astype(object)
    expected = wc.wcClusterQuality(D, integer_labels)
    observed = wc.wcClusterQuality(D, object_labels)
    assert list(observed["ASW"]) == list(expected["ASW"]) == [1, 2, 3, 10]


# --------------------------------------------------------------------------- M4


def _two_line_clusters(n_per: int):
    x = np.concatenate([np.linspace(0.0, 0.09, n_per), np.linspace(5.0, 5.09, n_per)])
    D = np.abs(x[:, None] - x[None, :])
    labels = np.repeat([1, 2], n_per)
    return x, D, labels


def _r_asw(session, x, labels, weights) -> float:
    values = ",".join(repr(float(v)) for v in x)
    session.r(
        "wc_fix_m4 <- suppressWarnings(wcClusterQuality(as.matrix(dist(c("
        + values
        + "))), c("
        + ",".join(str(int(v)) for v in labels)
        + "), weights=c("
        + ",".join(repr(float(v)) for v in weights)
        + ")))$stats['ASW']"
    )
    value = float(session.r("as.numeric(wc_fix_m4)")[0])
    session.r("rm(wc_fix_m4)")
    return value


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("n_per, weight", [(10, 0.1), (7, 1.0 / 7.0)], ids=["ten-0.1", "seven-1/7"])
def test_m4_cluster_weight_of_one_by_r_totals_keeps_asw_like_r(
    monkeypatch, r_parity_session, tier, n_per, weight
):
    x, D, labels = _two_line_clusters(n_per)
    weights = np.full(x.size, weight)
    expected = _r_asw(r_parity_session, x, labels, weights)
    assert expected == pytest.approx(1.0)
    _tier(monkeypatch, tier)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = wc.wcClusterQuality(D, labels, weights=weights)
    assert result["stats"]["ASW"] == pytest.approx(expected, rel=1e-12)
    observations = wc.wcSilhouetteObs(D, labels, weights=weights, measure="ASW")
    assert np.all(np.isfinite(observations))


@pytest.mark.parametrize("tier", TIERS)
def test_m4_genuinely_sub_one_clusters_still_lose_asw(monkeypatch, tier):
    x, D, labels = _two_line_clusters(5)
    weights = np.full(x.size, 0.15)  # 0.75 per cluster
    _tier(monkeypatch, tier)
    with pytest.warns(UserWarning, match="less than one observation"):
        result = wc.wcClusterQuality(D, labels, weights=weights)
    assert np.isnan(result["stats"]["ASW"])
    assert np.isfinite(result["stats"]["ASWw"])


# --------------------------------------------------------------------------- L1


@pytest.mark.parametrize("tier", TIERS)
def test_l1_joint_distance_weight_range_takes_the_stable_path(monkeypatch, tier):
    base = np.array([[0, 1, 4, 5], [1, 0, 3, 4], [4, 3, 0, 1], [5, 4, 1, 0]], dtype=float)
    labels = np.array([0, 0, 1, 1])
    _tier(monkeypatch, tier)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        unit = wc.wcClusterQuality(base, labels, weights=np.ones(4))["stats"]
        scaled = wc.wcClusterQuality(base * 1e100, labels, weights=np.full(4, 1e70))["stats"]
    # PBC and R2sq are scale invariant; CHsq keeps its absolute weight scale (n -> 4e70).
    assert scaled["PBC"] == pytest.approx(unit["PBC"], rel=1e-12)
    assert scaled["R2sq"] == pytest.approx(unit["R2sq"], rel=1e-12)
    assert scaled["PBC"] == pytest.approx(7.0 / np.sqrt(55.0), rel=1e-12)
    assert scaled["R2sq"] == pytest.approx(16.0 / 17.0, rel=1e-12)
    assert scaled["CHsq"] == pytest.approx(16.0 * (4.0 * 1e70 - 2.0), rel=1e-12)


# --------------------------------------------------------------------------- L3 / L4 / L7


def test_l3_negative_weights_follow_r_in_observation_silhouettes(r_parity_session):
    x = np.array([0.0, 1.0, 5.0, 6.0])
    D = np.abs(x[:, None] - x[None, :])
    labels = np.array([1, 1, 2, 2])
    weights = np.array([-1.0, 2.0, 1.0, 3.0])
    expected = np.asarray(
        r_parity_session.r(
            "wcSilhouetteObs(as.matrix(dist(c(0,1,5,6))), c(1,1,2,2), "
            "weights=c(-1,2,1,3), measure='ASWw')"
        ),
        dtype=float,
    )
    observed = wc.wcSilhouetteObs(D, labels, weights=weights, measure="ASWw")
    np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-12)


def test_l4_infinite_weight_gives_nan_like_r_not_an_overflow(r_parity_session):
    x = np.array([0.0, 1.0, 5.0, 6.0])
    D = np.abs(x[:, None] - x[None, :])
    labels = np.array([1, 1, 2, 2])
    weights = np.array([1.0, np.inf, 1.0, 1.0])
    expected = np.asarray(
        r_parity_session.r(
            "wcSilhouetteObs(as.matrix(dist(c(0,1,5,6))), c(1,1,2,2), "
            "weights=c(1,Inf,1,1), measure='ASWw')"
        ),
        dtype=float,
    )
    observed = wc.wcSilhouetteObs(D, labels, weights=weights, measure="ASWw")
    np.testing.assert_array_equal(np.isnan(observed), np.isnan(expected))
    np.testing.assert_allclose(observed[~np.isnan(expected)], expected[~np.isnan(expected)])


@pytest.mark.parametrize("weights", [[-5.0] * 4, [-1.0, 2.0, 1.0, 3.0], [1.0, 1.0, -2.0, 1.0]])
def test_l7_negative_kmedoids_weights_follow_r(r_parity_session, weights):
    x = np.array([0.0, 1.0, 5.0, 6.0])
    D = np.abs(x[:, None] - x[None, :])
    expected = np.asarray(
        r_parity_session.r(
            "wcKMedoids(as.matrix(dist(c(0,1,5,6))), k=2, cluster.only=TRUE, weights=c("
            + ",".join(repr(v) for v in weights)
            + "))"
        ),
        dtype=int,
    )
    observed = np.asarray(wc.wcKMedoids(D, 2, weights=np.asarray(weights), cluster_only=True))
    np.testing.assert_array_equal(observed, expected)


@pytest.mark.parametrize("weights", [[2.0, -1.0, 1.0, 1.0], [1.5, -0.5, 1.0, 1.0]])
@pytest.mark.parametrize("measure", ["ASW", "ASWw"])
def test_l3_negative_weight_in_a_unit_mass_cluster_follows_r(r_parity_session, weights, measure):
    D = np.array([[0, 1, 2, 3], [1, 0, 1, 2], [2, 1, 0, 1], [3, 2, 1, 0]], dtype=float)
    labels = np.array([1, 1, 2, 2])
    expected = np.asarray(
        r_parity_session.r(
            "suppressWarnings(wcSilhouetteObs(matrix(c(0,1,2,3, 1,0,1,2, 2,1,0,1, 3,2,1,0), 4), "
            f"c(1,1,2,2), weights=c({','.join(repr(v) for v in weights)}), measure='{measure}'))"
        ),
        dtype=float,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        observed = wc.wcSilhouetteObs(D, labels, weights=np.asarray(weights), measure=measure)
    np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-12)


# --------------------------------------------------------------------------- L5


@pytest.mark.parametrize("tier", ["compiled", "pure"])
def test_l5_private_quality_kernels_refuse_asymmetric_input_identically(tier):
    module = pytest.importorskip(
        "weightedcluster._wc_core" if tier == "compiled" else "weightedcluster._fallback"
    )
    rng = np.random.default_rng(3)
    X = rng.normal(size=(8, 2))
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    asymmetric = D.copy()
    asymmetric[0, 1] += 0.7
    labels = np.array([0, 0, 0, 1, 1, 1, 2, 2])
    with pytest.raises(ValueError, match="require a symmetric distance matrix"):
        module.cluster_quality(asymmetric, labels, None)
    module.cluster_quality(D, labels, None)  # control: symmetric input still works


@pytest.mark.parametrize("tier", ["compiled", "pure"])
@pytest.mark.parametrize("seed", [-1, 2**31, 2**40])
def test_l5_private_medoid_kernels_share_one_seed_domain(tier, seed):
    module = pytest.importorskip(
        "weightedcluster._wc_core" if tier == "compiled" else "weightedcluster._fallback"
    )
    rng = np.random.default_rng(1)
    X = rng.normal(size=(10, 2))
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    with pytest.raises(ValueError, match=r"between 0 and 2\*\*31 - 1"):
        module.weighted_medoids(D, 3, None, 50, 2, seed)
    for valid in (0, 2**31 - 1):
        module.weighted_medoids(D, 3, None, 50, 2, valid)


def test_l5_public_quality_is_unchanged_for_an_asymmetric_matrix():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(8, 2))
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    asymmetric = D.copy()
    asymmetric[0, 1] += 0.7
    labels = np.array([0, 0, 0, 1, 1, 1, 2, 2])
    with pytest.warns(UserWarning, match="lower triangle"):
        observed = wc.wcClusterQuality(asymmetric, labels)
    lower = np.tril(asymmetric, -1)
    expected = wc.wcClusterQuality(lower + lower.T, labels)
    assert observed["stats"] == expected["stats"]
