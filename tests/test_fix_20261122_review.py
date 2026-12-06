"""Regressions for the independent review of the 2026-11-22 repair cycle.

Each test names the review finding it covers; the ledger rows are NEW-11 onward
in ``docs/maintainers/WHOLE_CODEBASE_FIX_2026_11_22_LEDGER.csv``.

R2-1 -- R's ``format`` sizes the fixed-notation column by the widest value
        including its own sign, not by any sign in the column plus the widest
        digits; a column like ``c(-4, 93.6, 0, 1e6)`` stays fixed in R.
R2-2 -- R 4's ``round(x, d)`` chooses between the two neighbouring decimals by
        their distances to ``x`` computed in double precision, with ties to the
        even last digit; it is neither Python's ``round`` nor NumPy's.
        ``seqclustname(perc=True)`` labels use it as R does.
R2-3 -- the Python-only XB and PBM indices are ratios of weighted sums, so
        they do not depend on the scale of the weights; tiny weights must not
        turn XB into ``inf`` (its denominator underflowed) or PBM into a
        ``ZeroDivisionError`` (both weighted sums underflowed). No R oracle:
        R's ``wcClusterQuality`` has neither index.
R2-4 -- R's ASW guard ``any(xtabs(weights ~ clustering) < 1)`` totals each
        cluster with R's ``sum``: a sequential C ``long double`` running sum,
        rounded once to double. Neither the exactly rounded sum (``fsum``) nor
        NumPy's unrolled ``np.sum`` gives R's verdict on every cluster.
R2-5 -- the private medoid kernels share one seed precondition (audit L5):
        the compiled kernel accepted ``True`` and let pybind11 raise
        ``TypeError`` for floats, strings and integers beyond 64 bits, where
        the pure kernel raises ``ValueError``. Public callers pass seed 0.
        The same held for ``k``, ``max_iter`` and ``n_init``, which the pure
        kernel truncated with ``int()`` (2.5 and '3' accepted).
R3-1 -- the fuzzy functional summed all N x K terms with ``math.fsum`` for
        column-order invariance (L18), twelve times slower than a plain sum at
        N = 500,000; sorted rows added left to right keep the invariance, also
        for the non-contiguous arrays a column permutation produces (a plain
        ``sum(axis=1)`` broke it on 40 of 1,200 permuted copies).
R3-2 -- the strata feasibility check was a recursive matching over every
        stratum slot with an O(N) comparison per cluster: seconds for hundreds
        of clusters and ``RecursionError`` for about a thousand.
R3-3 -- that check gave every stratum one extra case whenever the rounding
        correction was positive (and none fewer when it was negative), but R
        moves exactly ``|correction|`` strata by one, so some impossible designs
        still drew until the 100,000-draw bound instead of being refused.
R3-4 -- repeated sequence column labels (or repeated state labels) silently
        lost property columns: the columns were collected in a dict keyed by
        name. R keeps every column in ``prop.only`` output; Python refuses
        repeated property names instead (audit L40, declared in
        docs/R_MIGRATION_GUIDE.md), and now does so before any is dropped.
R3-5 -- a repeated criterion was reported as "Unknown", and in the
        Python-only table it silently became another criterion (``asw, asw``
        gave ``asw, asww``), contrary to the documented rule that a repeated
        criterion is refused; R refuses every repeat in its own table.
R3-S1 -- (a suspicion of reviewer 3, confirmed) ``pam_n_init`` given as an
        array met NumPy's "truth value is ambiguous" error in the new
        deprecation check before the integer validation could refuse it. The
        parameter was removed on 2026-11-23 (owner decision), so every value,
        arrays included, is now refused as an unknown keyword.
R3-S2 -- (confirmed) an explicit ``membership_threashold=0`` beside the
        ``membership_threshold`` alias was not detected as a clash, because
        0 is also the default.
NEW-25 -- found by the late same-cause search for NEW-4: ``seqclararange``
        assumed a substitution cost of 2 for OM and OMspell without costs,
        where R's ``seqdist`` stops ("'sm' must be specified") and this
        package's ``bootclustrange`` and ``seqnullcqi`` refuse with that message.
NEW-26 -- found by the same search for NEW-5: a string or Boolean
        ``timecost`` and a string or Boolean cost matrix were accepted, where
        R's ``seqdist`` refuses them as it refuses such an ``indel``.
Notes of reviewer 2, also repaired: the flexible-beta linkage built its tie
key for every pair (an output-identical rewrite is tested by the existing
beta-flexible tests), and a missing ICU library was looked up again on every
collation call (43 ms each here), because ``lru_cache`` does not cache an
exception.

The authority, unless a test says otherwise, is live R (WeightedCluster 2.0, R 4.6.2) through the shared
``r_parity_session`` fixture.
"""

from __future__ import annotations

import sys
import warnings

import numpy as np
import pytest
import rpy2.robjects as ro
from traminex import seqdef

import weightedcluster as wc
from weightedcluster._utils import r_format_numeric_column, r_round

# --------------------------------------------------------------------------- R2-1

FORMAT_COLUMNS = [
    [-4.0, 93.6, 0.0, 1e6],
    [-4.0, 93.6],
    [-0.5, 123456.7],
    [-1e6, 0.25],
    [-0.001, 12345678.0],
    [-12.5, 0.125, 3.0],
]


@pytest.mark.parametrize("values", FORMAT_COLUMNS, ids=[str(v) for v in FORMAT_COLUMNS])
def test_r2_1_column_width_uses_each_values_own_sign(r_parity_session, values):
    ro.r.assign("fv", ro.FloatVector(values))
    expected = [str(text).strip() for text in r_parity_session.r("format(fv, digits = 7)")]
    assert [text.strip() for text in r_format_numeric_column(values, digits=7)] == expected


def test_r2_1_reviewer_example_stays_fixed():
    assert r_format_numeric_column([-4.0, 93.6, 0.0, 1e6]) == [
        "-4.0",
        "93.6",
        "0.0",
        "1000000.0",
    ]


# --------------------------------------------------------------------------- R2-2


def test_r2_2_reviewer_examples_round_as_r():
    # R 4.6.2: round(2032.45, 1) == 2032.4 and round(638.205, 2) == 638.2,
    # where Python's round on the exact binary value gives 2032.5 and 638.21.
    assert r_round(2032.45, 1) == 2032.4
    assert r_round(638.205, 2) == 638.2
    assert r_round(-2032.45, 1) == -2032.4
    assert r_round(1250.0, -2) == 1200.0
    assert r_round(10.425, 2) == 10.43


def test_r2_2_round_matches_live_r_on_decimal_ties_and_random_values(r_parity_session):
    values = np.asarray(
        r_parity_session.r(
            "local({ set.seed(20261123); n <- 3000; "
            "t <- (sample.int(2e6, n, TRUE) + 0.5) / 10^sample(0:4, n, TRUE); "
            "t <- t * sample(c(-1, 1), n, TRUE); "
            "c(t, rnorm(n) * 10^sample(-6:8, n, TRUE)) })"
        ),
        dtype=float,
    ).copy()
    digits = np.asarray(
        r_parity_session.r(
            "local({ set.seed(7); c(sample(0:4, 3000, TRUE), sample(-3:8, 3000, TRUE)) })"
        ),
        dtype=int,
    ).copy()
    ro.r.assign("rx", ro.FloatVector(values))
    ro.r.assign("rd", ro.IntVector(digits.tolist()))
    expected = np.asarray(r_parity_session.r("round(rx, rd)"), dtype=float).copy()
    observed = np.asarray(
        [r_round(x, int(d)) for x, d in zip(values, digits, strict=True)], dtype=float
    )
    mismatches = np.nonzero(observed != expected)[0]
    assert mismatches.size == 0, [
        (values[i], int(digits[i]), expected[i], observed[i]) for i in mismatches[:5]
    ]


def test_r2_2_seqclustname_percentages_round_as_r(r_parity_session):
    rows = [["a", "b"], ["a", "b"], ["a", "c"], ["b", "c"], ["b", "c"], ["b", "b"]]
    weights = [1.0, 1.0, 1.0, 997.0, 500.0, 500.0]
    sts = seqdef(np.array(rows, dtype=object), alphabet=["a", "b", "c"], weights=weights)
    group = np.array([1, 1, 1, 2, 2, 2])
    X = np.asarray(sts.data)
    D = (X[:, None, :] != X[None, :, :]).sum(-1).astype(float)
    observed = wc.seqclustname(sts, group, D, perc=True)
    expected = list(
        r_parity_session.r(
            "local({ s <- suppressMessages(seqdef(rbind(c('a','b'),c('a','b'),c('a','c'),"
            "c('b','c'),c('b','c'),c('b','b')), alphabet=c('a','b','c'), "
            "weights=c(1,1,1,997,500,500))); "
            "levels(suppressMessages(seqclustname(s, c(1,1,1,2,2,2), "
            "suppressMessages(seqdist(s, method='HAM')), perc=TRUE))) })"
        )
    )
    # 3 / 2000 is 0.15% and 1997 / 2000 is 99.85%: R prints 0.1 and 99.9.
    assert expected == ["a/1-b/1 (0.1%)", "b/1-c/1 (99.9%)"]
    assert list(observed.categories) == expected


# --------------------------------------------------------------------------- R2-3

XB_D = np.array(
    [[0, 1, 1e-100, 1e-100], [1, 0, 1, 1], [1e-100, 1, 0, 1], [1e-100, 1, 1, 0]], dtype=float
)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("weight", [1e-150, 1e-200, 1e-300])
def test_r2_3_xb_does_not_depend_on_the_weight_scale(weight):
    reference = wc.compute_internal_indices(XB_D, [1, 1, 2, 2])
    # Within-cluster squares 2, total weight 4, nearest medoids 1e-100 apart.
    assert reference["XB"] == 5e199
    scaled = wc.compute_internal_indices(XB_D, [1, 1, 2, 2], weights=np.full(4, weight))
    assert scaled["XB"] == reference["XB"]
    assert scaled["DB"] == reference["DB"]
    assert scaled["PBM"] == reference["PBM"]


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_r2_3_pbm_survives_weighted_sums_below_the_binary64_range():
    D = XB_D * 1e-30
    reference = wc.compute_internal_indices(D, [1, 1, 2, 2])
    assert 0.0 < reference["PBM"] < 1e-250
    scaled = wc.compute_internal_indices(D, [1, 1, 2, 2], weights=np.full(4, 1e-300))
    assert scaled["PBM"] == reference["PBM"]
    assert scaled["XB"] == reference["XB"]


# --------------------------------------------------------------------------- R2-4

TIERS = ["compiled", "numba", "pure"]


def _tier(monkeypatch, tier: str) -> None:
    if tier in ("numba", "pure"):
        monkeypatch.setitem(sys.modules, "weightedcluster._wc_core", None)
    if tier == "pure":
        monkeypatch.setitem(sys.modules, "weightedcluster._numba", None)


@pytest.mark.parametrize("tier", TIERS)
def test_r2_4_asw_guard_totals_clusters_as_r_sum_does(monkeypatch, r_parity_session, tier):
    x = np.array([0.0, 0.1, 0.2, 5.0, 5.1])
    D = np.abs(x[:, None] - x[None, :])
    labels = np.array([1, 1, 1, 2, 2])
    # Exactly 1 - 2^-54 - 2^-80, just below the midpoint of 1 - 2^-53 and 1:
    # fsum rounds it below one; R's long double running sum drops the 2^-80
    # and rounds the midpoint to the even neighbour, 1.
    weights = np.array([0.5, 0.5 - 2.0**-53, 2.0**-54 - 2.0**-80, 3.0, 3.0])
    ro.r.assign("g4D", ro.r["matrix"](ro.FloatVector(D.ravel()), nrow=5))
    ro.r.assign("g4w", ro.FloatVector(weights))
    ro.r.assign("g4c", ro.IntVector(labels.tolist()))
    assert list(r_parity_session.r("sprintf('%a', as.numeric(xtabs(g4w ~ g4c)))")) == [
        "0x1p+0",
        "0x1.8p+2",
    ]
    expected = float(
        r_parity_session.r("wcClusterQuality(g4D, g4c, weights = g4w)$stats['ASW']")[0]
    )
    assert np.isfinite(expected)
    _tier(monkeypatch, tier)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = wc.wcClusterQuality(D, labels, weights=weights)
    assert result["stats"]["ASW"] == pytest.approx(expected, rel=1e-12)


def test_r2_4_cluster_totals_match_r_on_near_midpoint_clusters(r_parity_session):
    from weightedcluster._quality_contract import has_cluster_weight_below_one

    rng = np.random.default_rng(7)
    clusters = []
    for _ in range(600):
        k = int(rng.integers(1, 19))
        parts = np.concatenate([[0.5, 0.5 - 2.0**-53], 2.0**-54 * rng.uniform(0.5, 1.5, k) / k])
        rng.shuffle(parts)
        clusters.append(parts)
    ro.r.assign("g4aw", ro.FloatVector(np.concatenate(clusters)))
    ro.r.assign(
        "g4ac", ro.IntVector([i + 1 for i, c in enumerate(clusters) for _ in range(c.size)])
    )
    r_below = np.asarray(
        r_parity_session.r("as.numeric(xtabs(g4aw ~ factor(g4ac, levels = unique(g4ac)))) < 1"),
        dtype=bool,
    ).copy()
    assert 0 < int(r_below.sum()) < len(clusters)
    observed = np.asarray(
        [has_cluster_weight_below_one(np.zeros(c.size, dtype=int), c) for c in clusters]
    )
    assert np.array_equal(observed, r_below), np.nonzero(observed != r_below)[0][:5]


# --------------------------------------------------------------------------- R2-5


@pytest.mark.parametrize("tier", ["compiled", "pure"])
@pytest.mark.parametrize(
    "seed", [True, np.True_, 1.5, 2.0, 2**70, "3"], ids=lambda value: repr(value)
)
def test_r2_5_medoid_kernels_refuse_non_integer_seeds_alike(tier, seed):
    module = pytest.importorskip(
        "weightedcluster._wc_core" if tier == "compiled" else "weightedcluster._fallback"
    )
    rng = np.random.default_rng(1)
    X = rng.normal(size=(10, 2))
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    with pytest.raises(ValueError, match=r"between 0 and 2\*\*31 - 1"):
        module.weighted_medoids(D, 3, None, 50, 2, seed)
    for valid in (np.int64(5), np.uint32(7), 0, 2**31 - 1):
        module.weighted_medoids(D, 3, None, 50, 2, valid)


@pytest.mark.parametrize("tier", ["compiled", "pure"])
@pytest.mark.parametrize("name", ["k", "max_iter", "n_init"])
@pytest.mark.parametrize("value", [True, 2.0, 2.5, "3"], ids=lambda value: repr(value))
def test_r2_5_medoid_kernels_refuse_non_integer_counts_alike(tier, name, value):
    module = pytest.importorskip(
        "weightedcluster._wc_core" if tier == "compiled" else "weightedcluster._fallback"
    )
    rng = np.random.default_rng(1)
    X = rng.normal(size=(10, 2))
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    args = {"k": 3, "max_iter": 50, "n_init": 2}
    args[name] = value
    with pytest.raises(ValueError, match=f"{name} must be an integer"):
        module.weighted_medoids(D, args["k"], None, args["max_iter"], args["n_init"], 0)


@pytest.mark.parametrize("tier", ["compiled", "pure"])
def test_r2_5_medoid_kernels_share_the_count_range(tier):
    module = pytest.importorskip(
        "weightedcluster._wc_core" if tier == "compiled" else "weightedcluster._fallback"
    )
    rng = np.random.default_rng(1)
    X = rng.normal(size=(10, 2))
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    for k, max_iter in ((2**40, 50), (3, 2**40)):
        with pytest.raises(ValueError):
            module.weighted_medoids(D, k, None, max_iter, 1, 0)
    # NumPy integers are integers, and counts below one still mean one.
    for max_iter, n_init in ((0, 1), (-1, -1), (50, 0)):
        result = module.weighted_medoids(D, np.int64(3), None, max_iter, n_init, 0)
        one = module.weighted_medoids(D, 3, None, max(1, max_iter), max(1, n_init), 0)
        assert np.array_equal(result[0], one[0])
        assert np.array_equal(result[1], one[1])
        assert result[2] == one[2]


# --------------------------------------------------------------------------- R2 note: ICU


def test_r2_note_missing_icu_is_looked_up_once(monkeypatch):
    from weightedcluster import _r_collation

    calls = []

    def missing(name):
        calls.append(name)
        return None

    _r_collation._icu_collation_api.cache_clear()
    monkeypatch.setattr(_r_collation.ctypes.util, "find_library", missing)
    try:
        for _ in range(3):
            assert _r_collation.r_sort_strings_or_codepoints(["b", "B", "a"]) == ["B", "a", "b"]
            with pytest.raises(RuntimeError, match="ICU is required"):
                _r_collation._icu_collation_api()
    finally:
        _r_collation._icu_collation_api.cache_clear()
    assert calls == ["icui18n"]


# --------------------------------------------------------------------------- R3-1


def test_r3_1_functional_ignores_column_order_and_memory_layout():
    from weightedcluster.fuzzy import _stable_fuzzy_functional

    rng = np.random.default_rng(11)
    for _ in range(200):
        n, k = int(rng.integers(2, 60)), int(rng.integers(2, 9))
        d = rng.gamma(2.0, size=(n, k)) * 10.0 ** int(rng.integers(-3, 4))
        u = rng.dirichlet(np.ones(k), size=n)
        w = rng.uniform(0.1, 3.0, size=n)
        reference = _stable_fuzzy_functional(d, u, 1.7, w)
        for _ in range(4):
            perm = rng.permutation(k)
            assert _stable_fuzzy_functional(d[:, perm], u[:, perm], 1.7, w) == reference
            assert (
                _stable_fuzzy_functional(
                    np.asfortranarray(d[:, perm]), np.ascontiguousarray(u[:, perm]), 1.7, w
                )
                == reference
            )
        assert reference == pytest.approx(float((d * u**1.7 * w[:, None]).sum()), rel=1e-13)


# --------------------------------------------------------------------------- R3-2 / R3-3


def _three_strata_design(cluster_rows):
    """300 rows in three strata of 100; ``cluster_rows[s]`` lists stratum s's clusters."""
    labels = np.concatenate([np.resize(np.asarray(clusters), 100) for clusters in cluster_rows])
    strata = np.repeat(["s0", "s1", "s2"], 100)
    return labels, strata


def _refusal(labels, strata, sample_size):
    from weightedcluster._boot_controls import _refuse_impossible_design, _strata_indices

    k = int(len(np.unique(labels)))
    _refuse_impossible_design(
        sampling="strata",
        sample_size=sample_size,
        strata_idx=_strata_indices(strata),
        medoids=None,
        clustering={f"cluster{k}": labels},
        kvals=[k],
    )


def test_r3_3_positive_correction_moves_only_one_stratum():
    # 7 cases over three equal strata: base (2, 2, 2) and one stratum gets a
    # third case, so strata s0 and s1 (three clusters each) cannot both be full.
    labels, strata = _three_strata_design([[1, 2, 3], [4, 5, 6], [7]])
    X = np.random.default_rng(1).integers(1, 4, size=(300, 4))
    with pytest.raises(ValueError, match="cannot contain every cluster"):
        wc.bootclustrange(
            {"kvals": [7], "clustering": {"cluster7": labels}},
            X,
            seqdist_args={"method": "HAM"},
            R=1,
            sample_size=7,
            sampling="strata",
            strata=strata,
        )


def test_r3_3_negative_correction_takes_a_case_from_one_stratum():
    # 8 cases: base (3, 3, 3) and one stratum loses a case; nine clusters, three
    # per stratum, therefore never fit.
    labels, strata = _three_strata_design([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    with pytest.raises(ValueError, match="cannot contain every cluster"):
        _refusal(labels, strata, 8)


def test_r3_3_feasible_corrections_are_not_refused():
    labels, strata = _three_strata_design([[1, 2, 3], [4, 5, 6], [7]])
    _refusal(labels, strata, 8)  # allocation (3, 3, 2) covers all seven
    labels, strata = _three_strata_design([[1, 2, 3], [4, 5], [6, 7]])
    _refusal(labels, strata, 7)  # allocation (3, 2, 2) covers all seven


def test_r3_2_many_clusters_neither_recurse_nor_stall():
    import time

    rng = np.random.default_rng(0)
    n_obs, clusters = 4_800, 1_200
    labels = rng.integers(1, clusters + 1, size=n_obs)
    labels[:clusters] = np.arange(1, clusters + 1)
    strata = np.where(np.arange(n_obs) % 2 == 0, "s1", "s2")
    start = time.perf_counter()
    _refusal(labels, strata, 1_300)
    with pytest.raises(ValueError, match="cannot contain every cluster"):
        _refusal(labels, strata, 1_199)
    # Generous bound: the recursive matcher took 13.7 s before RecursionError.
    assert time.perf_counter() - start < 5.0


# --------------------------------------------------------------------------- R3-4

DUP_X = np.random.default_rng(0).integers(1, 4, size=(12, 6))
DUP_D = (DUP_X[:, None, :] != DUP_X[None, :, :]).sum(-1).astype(float)


def test_r3_4_r_keeps_every_repeated_state_column(r_parity_session):
    # The behaviour Python declines to copy: R returns both "a" columns.
    ro.r.assign("dupX", ro.r["matrix"](ro.IntVector(DUP_X.T.ravel().tolist()), nrow=12))
    names = list(
        r_parity_session.r(
            "local({ df <- as.data.frame(dupX); names(df) <- c('a','a','b','c','d','e'); "
            "s <- suppressMessages(seqdef(df)); d <- suppressMessages(seqdist(s, method='HAM')); "
            "names(suppressMessages(seqpropclust(s, d, properties='state', prop.only=TRUE))) })"
        )
    )
    assert names == ["a", "a", "b", "c", "d", "e"]


def test_r3_4_repeated_column_labels_are_refused_not_dropped():
    import pandas as pd

    frame = pd.DataFrame(DUP_X, columns=["a", "a", "b", "c", "d", "e"])
    with pytest.raises(ValueError, match="duplicated: a"):
        wc.seqpropclust(frame, DUP_D, properties=["state"], prop_only=True)
    sts = seqdef(DUP_X, cnames=["a", "a", "b", "c", "d", "e"])
    with pytest.raises(ValueError, match="duplicated: a"):
        wc.seqpropclust(sts, DUP_D, properties=["state"], prop_only=True)


@pytest.mark.parametrize("family", ["state", "duration", "spell.dur", "spell.age"])
def test_r3_4_repeated_state_labels_are_refused(family):
    sts = seqdef(DUP_X, labels=["x", "x", "y"])
    with pytest.raises(ValueError, match="state labels must be unique.*duplicated: x"):
        wc.seqpropclust(sts, DUP_D, properties=[family], prop_only=True)


def test_r3_4_unique_labels_still_give_every_column():
    sts = seqdef(DUP_X, labels=["x", "y", "z"], cnames=["a", "b", "c", "d", "e", "f"])
    state = wc.seqpropclust(sts, DUP_D, properties=["state"], prop_only=True)
    assert list(state.columns) == ["a", "b", "c", "d", "e", "f"]
    duration = wc.seqpropclust(sts, DUP_D, properties=["duration"], prop_only=True)
    assert {"x", "y", "z"} <= set(duration.columns)


# --------------------------------------------------------------------------- R3-5


def _criteria(values):
    from weightedcluster.seqclararange import (
        _ALLOWED_SEQCLARA_CRITERIA,
        _normalize_criteria,
    )

    return _normalize_criteria(values, default=("distance",), allowed=_ALLOWED_SEQCLARA_CRITERIA)


@pytest.mark.parametrize("values", [["ams", "ams"], ["distance", "db", "distance"]])
def test_r3_5_r_refuses_repeats_and_python_says_why(r_parity_session, values):
    ro.r.assign("crit5", ro.StrVector(values))
    assert bool(
        r_parity_session.r("any(is.na(pmatch(crit5, c('distance','db','xb','pbm','ams'))))")[0]
    )
    with pytest.raises(ValueError, match="is given more than once"):
        _criteria(values)


@pytest.mark.parametrize("values", [["asw", "asw"], ["ch", "ch"]])
def test_r3_5_python_only_repeats_are_refused_not_expanded(values):
    with pytest.raises(ValueError, match="is given more than once"):
        _criteria(values)


def test_r3_5_a_prefix_of_a_requested_choice_names_the_conflict(r_parity_session):
    assert bool(
        r_parity_session.r("is.na(pmatch(c('pbm','p'), c('distance','db','xb','pbm','ams'))[2])")[0]
    )
    with pytest.raises(ValueError, match="'p' matches 'pbm', which is already requested"):
        _criteria(["pbm", "p"])


def test_r3_5_unknown_and_distinct_criteria_are_unchanged():
    with pytest.raises(ValueError, match="Unknown criteria 'foo'"):
        _criteria(["foo"])
    assert _criteria(["asw", "asww"]) == ["asw", "asww"]
    assert _criteria(["p", "a"]) == ["pbm", "ams"]


# --------------------------------------------------------------------------- R3-S1 / R3-S2


@pytest.mark.parametrize("value", [np.array([2, 3]), np.array([3]), "2"], ids=repr)
def test_r3_s1_pam_n_init_of_any_type_is_refused_as_an_unknown_keyword(value):
    X = np.random.default_rng(0).integers(1, 4, size=(12, 4))
    with pytest.raises(TypeError, match="unexpected keyword argument 'pam_n_init'"):
        wc.seqclararange(
            X,
            R=2,
            sample_size=12,
            kvals=[2],
            seqdist_args={"method": "HAM"},
            criteria=("distance",),
            random_state=1,
            pam_n_init=value,
        )


def test_r3_s2_explicit_r_spelling_beside_the_alias_is_a_clash():
    import inspect

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X = np.random.default_rng(0).integers(1, 4, size=(12, 4))
    U = np.random.default_rng(1).dirichlet(np.ones(2), size=12)
    sts = seqdef(X)
    with pytest.raises(TypeError, match="give only one"):
        wc.fuzzyseqplot(sts, group=U, membership_threashold=0, membership_threshold=0.4)
    with pytest.raises(TypeError, match="give only one"):
        wc.fuzzyseqplot(sts, group=U, membership_threashold=0.2, membership_threshold=0.4)
    # The alias alone, and the R spelling alone, still work; the signature
    # still shows R's default of 0.
    wc.fuzzyseqplot(sts, group=U, membership_threshold=0.4)
    wc.fuzzyseqplot(sts, group=U, membership_threashold=0)
    plt.close("all")
    default = inspect.signature(wc.fuzzyseqplot).parameters["membership_threashold"].default
    assert default == 0 and repr(default) == "0"


# --------------------------------------------------------------------------- NEW-25

NEW25_X = np.array(
    [[1, 1, 2, 2], [1, 2, 2, 3], [2, 2, 3, 3], [3, 3, 1, 1], [1, 1, 1, 2], [2, 3, 3, 3]]
)


def test_new25_om_without_costs_is_refused_as_r_does(r_parity_session):
    message = str(
        r_parity_session.r(
            "tryCatch(seqdist(suppressMessages(seqdef(rbind(c('a','b'), c('b','a')))), "
            "method = 'OM'), error = function(e) conditionMessage(e))"
        )[0]
    )
    assert message == "'sm' must be specified"
    for method in ("OM", "OMSPELL"):
        with pytest.raises(ValueError, match="'sm' must be specified"):
            wc.seqclararange(
                NEW25_X,
                R=2,
                sample_size=6,
                kvals=[2],
                seqdist_args={"method": method},
                criteria=("distance",),
                random_state=1,
            )


def test_new25_explicit_costs_still_work_alike_in_every_workflow():
    out = wc.seqclararange(
        NEW25_X,
        R=2,
        sample_size=6,
        kvals=[2],
        seqdist_args={"method": "OM", "sm": 2.0},
        criteria=("distance",),
        random_state=1,
    )
    assert np.isfinite(out["stats"]["Avg dist"]).all()
    for method in ("OM", "OMSPELL"):
        with pytest.raises(ValueError, match="'sm' must be specified"):
            wc.bootclustrange(
                out,
                NEW25_X,
                seqdist_args={"method": method},
                R=1,
                sample_size=6,
                sampling="random",
                random_state=1,
            )


# --------------------------------------------------------------------------- NEW-26


@pytest.mark.parametrize(
    ("r_arguments", "config", "field"),
    [
        (
            "method='OMspell', sm=sm, expcost='0.5'",
            {"method": "OMSPELL", "sm": 2.0, "timecost": "0.5"},
            "timecost",
        ),
        (
            "method='OMspell', sm=sm, expcost=TRUE",
            {"method": "OMSPELL", "sm": 2.0, "timecost": True},
            "timecost",
        ),
        (
            "method='OM', sm=matrix(c('0','2','2','0'), 2), indel=1",
            {"method": "OM", "sm": np.array([["0", "2"], ["2", "0"]])},
            "substitution_costs",
        ),
        (
            "method='OM', sm=matrix(c(FALSE,TRUE,TRUE,FALSE), 2), indel=1",
            {"method": "OM", "sm": np.array([[False, True], [True, False]])},
            "substitution_costs",
        ),
        ("method='OM', sm=TRUE, indel=1", {"method": "OM", "sm": True}, "substitution_costs"),
    ],
    ids=[
        "string-timecost",
        "boolean-timecost",
        "string-costs",
        "boolean-costs",
        "boolean-scalar-cost",
    ],
)
def test_new26_non_numeric_costs_are_refused_as_r_refuses_them(
    r_parity_session, r_arguments, config, field
):
    from weightedcluster._seqdist import normalize_seqdist_config

    refused = r_parity_session.r(
        "local({ s <- suppressMessages(seqdef(rbind(c('a','b','b'), c('a','a','b')))); "
        "sm <- matrix(2, 2, 2); diag(sm) <- 0; "
        f"inherits(try(suppressMessages(seqdist(s, {r_arguments})), silent=TRUE), 'try-error') }})"
    )[0]
    assert bool(refused)
    with pytest.raises(ValueError, match=f"seqdist_args\\['{field}'\\] must be numeric"):
        normalize_seqdist_config(config)
    with pytest.raises(ValueError, match=f"seqdist_args\\['{field}'\\] must be numeric"):
        normalize_seqdist_config(config, allow_named_costs=True)
