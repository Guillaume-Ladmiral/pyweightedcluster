"""Regressions for the 2026-11-22 integrated audit, slice F (CLARA and fuzzy clustering).

M10 -- a draw with fewer distinct cases than k stops, as R's ``cutree`` does.
M11 -- ``dlambda`` adapts the noise distance for NCdd only, as R's ``wfcmdd``.
L15 -- ``evol.diss`` follows the selection direction of every criterion.
L16 -- the PCMdd functional includes the eta term.
L17 -- ``pam_n_init`` had no effect in seqclararange; deprecated in this cycle, then
       removed by the owner's decision of 2026-11-23, so both entry points refuse it.
L18 -- the Ward-versus-fanny start comparison reproduces R's exact ties.
L19 -- criteria and method matching follow R's ``pmatch``.
L21 -- NCdd without ``dnoise`` or ``dlambda`` stops with R's message.
L22 -- ``wcFuzzyRange(method="PCMdd")`` runs several k with one eta per k.
L23 -- ``fuzzyseqplot`` draws no empty panel and orders panels as R does.
L24 -- an ARI with a zero denominator is NaN, as in R.
L25 -- ``seqclararange(method="hncdd")`` accepts any finite m, as ``fcmdd`` does.
L61 -- ``fuzzyseqplot`` accepts the spelling ``membership_threshold`` as an alias.
"""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import pytest
import rpy2.robjects as ro

from weightedcluster import seqclararange, seqclararange_family
from weightedcluster._seqclara_runtime import stability_metrics
from weightedcluster.aggregate import wcAggregateCases
from weightedcluster.fuzzy import _prepare_fuzzyseqplot_data, fcmdd, fuzzyseqplot, wcFuzzyRange
from weightedcluster.seqclararange import _normalize_criteria, _reaggregate_sampled_cases

from .test_r_parity_weightedcluster_2_0_phase2 import (
    _assert_seqclara_range_matches_live_r,
    _seqclara_python_replay_plan,
)


def _make_data(seed: int, n: int = 90, T: int = 7, npat: int = 26, states: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    patterns = rng.integers(0, states, size=(npat, T))
    return patterns[rng.integers(0, npat, n)]


def _ham(X: np.ndarray) -> np.ndarray:
    return (X[:, None, :] != X[None, :, :]).sum(-1).astype(float)


# --------------------------------------------------------------------------- M10


def _r_seqclararange_error(session, X: np.ndarray, *, kvals, sample_size, method) -> str:
    session._assign_matrix("m10X", np.asarray(X, dtype=float) + 1.0)
    return str(
        session.r(
            "local({ s <- suppressMessages(TraMineR::seqdef(m10X)); set.seed(1); "
            "tryCatch({ suppressWarnings(suppressMessages(WeightedCluster::seqclararange(s, R=2, "
            f"sample.size={int(sample_size)}, kvals={int(kvals)}, method='{method}', dnoise=0.5, "
            "seqdist.args=list(method='HAM')))); 'no error' }, "
            "error=function(e) conditionMessage(e)) })"
        )[0]
    )


@pytest.mark.parametrize("method", ["crisp", "fuzzy", "noise"])
def test_m10_k_above_the_distinct_cases_stops_like_r(r_parity_session, method):
    rng = np.random.default_rng(11)
    base = rng.integers(0, 3, size=(4, 5))
    X = base[np.tile(np.arange(4), 3)]
    expected = _r_seqclararange_error(r_parity_session, X, kvals=5, sample_size=10, method=method)
    assert expected == "elements of 'k' must be between 1 and 4"
    with pytest.raises(ValueError, match=r"^elements of 'k' must be between 1 and 4$"):
        seqclararange(
            X,
            R=2,
            sample_size=10,
            kvals=[5],
            method=method,
            dnoise=0.5 if method == "noise" else None,
            seqdist_args={"method": "HAM"},
            # Every draw holds all four distinct cases, as R's first draw does.
            replay_samples=np.tile(np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1]), (2, 1)),
            random_state=1,
        )


def test_m10_reaggregation_never_falls_back_to_the_raw_draw():
    Xagg = np.arange(12).reshape(6, 2)
    with pytest.raises(ValueError, match=r"elements of 'k' must be between 1 and 2"):
        _reaggregate_sampled_cases(
            rng_local=np.random.default_rng(0),
            Xagg=Xagg,
            agg_index=np.arange(6),
            probs=np.full(6, 1.0 / 6.0),
            sample_size=5,
            min_unique=3,
            sampled_idx=np.array([0, 1, 0, 1, 1]),
        )


# --------------------------------------------------------------------------- M11 / L21


def _fcmdd_case():
    from weightedcluster._seqdist import sequences_distance

    rng = np.random.default_rng(5)
    X = rng.integers(0, 3, size=(14, 6))
    D = sequences_distance(X, metric="LCS", normalize=True)
    w = rng.uniform(0.5, 3.0, D.shape[0])
    U0 = np.zeros((D.shape[0], 3))
    U0[np.arange(D.shape[0]), np.arange(D.shape[0]) % 3] = 1.0
    return D, w, U0


def _r_wfcmdd(session, D, U0, w, *, method, m, dnoise=None, dlambda=None):
    session._assign_matrix("fD", D)
    session._assign_matrix("fU", U0)
    ro.r.assign("fw", ro.FloatVector(w))

    def literal(value):
        return "NULL" if value is None else repr(float(value))

    session.r(
        f"fres <- WeightedCluster:::wfcmdd(fD, fU, weights=fw, method='{method}', m={m}, "
        f"dnoise={literal(dnoise)}, dlambda={literal(dlambda)})"
    )
    return {
        "functional": float(np.asarray(session.r("fres$functional"))[0]),
        "memb": np.asarray(session.r("fres$memb"), dtype=float),
        "medoids": [int(v) - 1 for v in session.r("fres$mobileCenters")],
        "dnoise": float(np.asarray(session.r("fres$dnoise"))[0]),
    }


def test_m11_hncdd_ignores_dlambda_like_r(r_parity_session):
    D, w, U0 = _fcmdd_case()
    expected = _r_wfcmdd(r_parity_session, D, U0, w, method="HNCdd", m=1.5, dnoise=0.6, dlambda=0.3)
    observed = fcmdd(D, U0, weights=w, method="HNCdd", m=1.5, dnoise=0.6, dlambda=0.3)
    assert observed["functional"] == pytest.approx(expected["functional"], rel=1e-14)
    np.testing.assert_array_equal(observed["memb"], expected["memb"])
    assert observed["mobileCenters"] == expected["medoids"]
    assert observed["dnoise"] == expected["dnoise"] == 0.6


def test_m11_ncdd_still_adapts_its_noise_distance_like_r(r_parity_session):
    D, w, U0 = _fcmdd_case()
    expected = _r_wfcmdd(r_parity_session, D, U0, w, method="NCdd", m=1.5, dlambda=0.3)
    observed = fcmdd(D, U0, weights=w, method="NCdd", m=1.5, dlambda=0.3)
    assert observed["functional"] == pytest.approx(expected["functional"], rel=1e-13)
    np.testing.assert_allclose(observed["memb"], expected["memb"], rtol=0.0, atol=1e-13)
    assert observed["dnoise"] == pytest.approx(expected["dnoise"], rel=1e-14)


def test_m11_seqclararange_hncdd_ignores_dlambda():
    X = _make_data(3)
    common = dict(
        R=3,
        sample_size=30,
        kvals=[3],
        method="hncdd",
        dnoise=2.0,
        seqdist_args={"method": "HAM"},
        random_state=4,
    )
    plain = seqclararange(X, **common)
    adaptive = seqclararange(X, dlambda=0.3, **common)
    assert adaptive["clara"][3]["medoids"] == plain["clara"][3]["medoids"]
    np.testing.assert_array_equal(
        adaptive["clustering"]["cluster3"], plain["clustering"]["cluster3"]
    )


def test_l21_ncdd_without_dnoise_or_dlambda_stops_like_r(r_parity_session):
    D, w, U0 = _fcmdd_case()
    r_parity_session._assign_matrix("nD", D)
    r_parity_session._assign_matrix("nU", U0)
    r_message = str(
        r_parity_session.r(
            "tryCatch(WeightedCluster:::wfcmdd(nD, nU, method='NCdd'), "
            "error=function(e) conditionMessage(e))"
        )[0]
    )
    assert r_message == "Must provide a value for dnoise or dlambda"
    with pytest.raises(ValueError, match="^Must provide a value for dnoise or dlambda$"):
        fcmdd(D, U0, weights=w, method="NCdd", m=1.5)


# --------------------------------------------------------------------------- L15


@pytest.mark.parametrize(
    "criterion",
    [
        "distance",
        "db",
        "xb",
        "pbm",
        "ams",
        "pbc",
        "hg",
        "hgsd",
        "asw",
        "asww",
        "ch",
        "r2",
        "chsq",
        "r2sq",
        "hc",
    ],
)
def test_l15_evol_diss_follows_the_selection_direction(criterion):
    X = _make_data(1)
    out = seqclararange(
        X,
        R=8,
        sample_size=12,
        kvals=[3],
        criteria=criterion,
        seqdist_args={"method": "HAM"},
        random_state=3,
    )
    clara = out["clara"][3]
    objective = np.asarray(clara["iter.objective"], dtype=float)
    maximized = criterion not in {"distance", "db", "xb", "hc"}
    expected = np.maximum.accumulate(objective) if maximized else np.minimum.accumulate(objective)
    np.testing.assert_array_equal(np.asarray(clara["evol.diss"], dtype=float), expected)
    assert clara["evol.diss"][-1] == clara["objective"]
    assert clara["objective"] == objective[clara["iteration"] - 1]


# --------------------------------------------------------------------------- L16


def test_l16_pcmdd_functional_includes_the_eta_term(r_parity_session):
    D, w, U0 = _fcmdd_case()
    eta = np.array([0.4, 0.5, 0.6])
    out = fcmdd(D, U0, weights=w, method="PCMdd", m=1.5, eta=eta)
    u = np.asarray(out["memb"], dtype=float)
    dist = D[:, out["mobileCenters"]]
    expected = sum(
        float(np.sum(dist[:, k] * u[:, k] ** 1.5 * w))
        + float(np.sum(eta[k] * (1.0 - u[:, k]) ** 1.5 * w))
        for k in range(3)
    )
    assert out["functional"] == pytest.approx(expected, rel=1e-13)
    # R's wfcmdd loops k over 1:(kMov + 1) for PCMdd and fails with "subscript
    # out of bounds" (declared in docs/R_MIGRATION_GUIDE.md).
    r_parity_session._assign_matrix("pD", D)
    r_parity_session._assign_matrix("pU", U0)
    message = str(
        r_parity_session.r(
            "tryCatch({WeightedCluster:::wfcmdd(pD, pU, method='PCMdd', m=1.5, "
            "eta=c(0.4, 0.5, 0.6)); 'no error'}, error=function(e) conditionMessage(e))"
        )[0]
    )
    assert message == "subscript out of bounds"


# --------------------------------------------------------------------------- L17


def test_l17_pam_n_init_is_removed_from_both_entry_points():
    X = _make_data(1)
    common = dict(R=3, sample_size=12, kvals=[2], seqdist_args={"method": "HAM"}, random_state=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        seqclararange(X, **common)
    for entry in (seqclararange, seqclararange_family):
        assert "pam_n_init" not in inspect.signature(entry).parameters
        # Even the former default is refused: R's seqclararange has no such argument.
        for value in (2, 7):
            with pytest.raises(TypeError, match="unexpected keyword argument 'pam_n_init'"):
                entry(X, pam_n_init=value, **common)


# --------------------------------------------------------------------------- L18


def _run_live_r_case(
    session, *, seed, method, kvals, dnoise=None, norm="none", R=4, sample_size=30
):
    X = _make_data(seed)
    nagg = len(np.unique(X, axis=0))
    replay1b = np.random.default_rng(seed + 100).integers(1, nagg + 1, size=(R, sample_size))
    expected = session.seqclararange_complete_contract(
        X + 1,
        kvals=kvals,
        R=R,
        sample_size=sample_size,
        method=method,
        criteria=("distance",),
        stability=True,
        dnoise=dnoise,
        m=1.5,
        replay_samples_1b=replay1b,
        seqdist_method="LCS",
        seqdist_norm=norm,
    )
    actual = seqclararange(
        X + 1,
        R=R,
        sample_size=sample_size,
        kvals=kvals,
        seqdist_args={"method": "LCS", "norm": norm},
        method=method,
        criteria="distance",
        stability=True,
        dnoise=dnoise,
        m=1.5,
        replay_samples=replay1b - 1,
        replay_initial_memberships=_seqclara_python_replay_plan(expected, R=R),
        random_state=1,
    )
    return actual, expected


# The audit's replay case (E/verify/vc06.log) is seed 2, fuzzy, norm "none";
# the noise case adds the K+1-column membership. The "maxlength" variants of
# the audit probe also differ from R, but through NEW-1 below (an exact tie of
# two medoid candidates that R's BLAS rounding breaks), not through L18.
@pytest.mark.parametrize("method, dnoise, norm", [("fuzzy", None, "none"), ("noise", 0.5, "none")])
def test_l18_ward_fanny_exact_tie_keeps_fanny_like_r(r_parity_session, method, dnoise, norm):
    actual, expected = _run_live_r_case(
        r_parity_session, seed=2, method=method, kvals=[2, 3, 4], dnoise=dnoise, norm=norm
    )
    _assert_seqclara_range_matches_live_r(actual, expected)


def test_l18_the_audit_tie_has_equal_functionals_in_python(r_parity_session):
    X = _make_data(2)
    nagg = len(np.unique(X, axis=0))
    replay1b = np.random.default_rng(102).integers(1, nagg + 1, size=(4, 30))
    expected = r_parity_session.seqclararange_complete_contract(
        X + 1,
        kvals=[3],
        R=4,
        sample_size=30,
        method="fuzzy",
        criteria=("distance",),
        stability=True,
        m=1.5,
        replay_samples_1b=replay1b,
        seqdist_method="LCS",
    )
    from weightedcluster._seqdist import sequences_distance

    plan = expected["initial_memberships"][3][1]
    Xagg = X[wcAggregateCases(X)["aggIndex"]]
    D = sequences_distance(Xagg[plan["sample_unique_indices_0b"]], metric="LCS", normalize=False)
    w = plan["sample_weights"]
    functionals = [
        fcmdd(D, np.asarray(plan[name]), weights=w, method="FCMdd", m=1.5)["functional"]
        for name in ("ward", "fanny")
    ]
    assert functionals[0] == functionals[1]


def test_new1_exact_medoid_cost_ties_take_the_first_candidate(r_parity_session):
    """NEW-1: R breaks an exact tie of candidate costs by its BLAS rounding.

    Seed 2, k = 3, iteration 2, LCS "maxlength": from R's own Ward start, the
    third cluster's candidates 3 and 17 have the same exact cost (26/7). R's
    OpenBLAS dot product rounds them 8.9e-16 apart and picks 17; Python
    compares exact values and keeps the first candidate, as ``which.min`` does
    on exact values. Declared in docs/R_MIGRATION_GUIDE.md.
    """
    from fractions import Fraction

    from weightedcluster._seqdist import sequences_distance

    X = _make_data(2)
    nagg = len(np.unique(X, axis=0))
    replay1b = np.random.default_rng(102).integers(1, nagg + 1, size=(4, 30))
    expected = r_parity_session.seqclararange_complete_contract(
        X + 1,
        kvals=[3],
        R=4,
        sample_size=30,
        method="fuzzy",
        criteria=("distance",),
        stability=True,
        m=1.5,
        replay_samples_1b=replay1b,
        seqdist_method="LCS",
        seqdist_norm="maxlength",
    )
    # Copy at once: a later R call may reuse memory a numpy view points to.
    plan = {
        key: np.array(value, copy=True)
        for key, value in expected["initial_memberships"][3][1].items()
    }
    Xagg = X[wcAggregateCases(X)["aggIndex"]]
    Xs = Xagg[plan["sample_unique_indices_0b"]]
    raw = sequences_distance(Xs, metric="LCS", normalize=False)
    D = sequences_distance(Xs, metric="LCS", norm="maxlength")
    u0 = plan["ward"]
    w = plan["sample_weights"]
    members = np.flatnonzero(u0[:, 2] == 1.0)
    exact = {
        j: sum(Fraction(float(w[i])) * Fraction(float(raw[i, j])) for i in members) / 7
        for j in (3, 17)
    }
    assert exact[3] == exact[17] == Fraction(26, 7)
    first_sweep = fcmdd(D, u0, weights=w, method="FCMdd", m=1.5, max_iter=1)
    assert first_sweep["mobileCenters"][2] == 3
    r_parity_session._assign_matrix("tD", D)
    r_parity_session._assign_matrix("tU", u0)
    ro.r.assign("tw", ro.FloatVector(w))
    r_costs = np.array(
        r_parity_session.r("as.numeric((tU[, 3]^1.5 * tw) %*% tD[, c(4, 18)])"), copy=True
    )
    assert r_costs[0] != r_costs[1]
    assert int(np.argmin(r_costs)) == 1  # R picks candidate 17 (1-based 18)


# --------------------------------------------------------------------------- L19


@pytest.mark.parametrize(
    "criteria",
    [["p"], ["pb"], ["a"], ["x"], ["distance", "d"], ["d", "distance"], ["db", "d"]],
)
def test_l19_r_criteria_match_like_pmatch(r_parity_session, criteria):
    ro.r.assign("crit", ro.StrVector(criteria))
    expected_index = [
        int(v) for v in r_parity_session.r("pmatch(crit, c('distance', 'db', 'xb', 'pbm', 'ams'))")
    ]
    table = ["distance", "db", "xb", "pbm", "ams"]
    expected = [table[index - 1] for index in expected_index]
    from weightedcluster.seqclararange import _ALLOWED_SEQCLARA_CRITERIA

    observed = _normalize_criteria(
        criteria, default=("distance",), allowed=_ALLOWED_SEQCLARA_CRITERIA
    )
    assert observed == expected


@pytest.mark.parametrize(
    "criteria", [["distance", "distance"], ["Distance"], ["DB"], ["d"], [""], ["pbm", "pbm"]]
)
def test_l19_criteria_r_refuses_are_refused(r_parity_session, criteria):
    ro.r.assign("crit", ro.StrVector(criteria))
    assert bool(
        np.asarray(
            r_parity_session.r("any(is.na(pmatch(crit, c('distance', 'db', 'xb', 'pbm', 'ams'))))")
        )[0]
    )
    from weightedcluster.seqclararange import _ALLOWED_SEQCLARA_CRITERIA

    with pytest.raises(ValueError, match="criteria"):
        _normalize_criteria(criteria, default=("distance",), allowed=_ALLOWED_SEQCLARA_CRITERIA)


def test_l19_python_only_criteria_and_methods_match_case_sensitively():
    from weightedcluster.seqclararange import _ALLOWED_SEQCLARA_CRITERIA

    assert _normalize_criteria(
        ["asw", "hg", "r2sq"], default=("distance",), allowed=_ALLOWED_SEQCLARA_CRITERIA
    ) == [
        "asw",
        "hg",
        "r2sq",
    ]
    with pytest.raises(ValueError, match="criteria"):
        _normalize_criteria(["ASW"], default=("distance",), allowed=_ALLOWED_SEQCLARA_CRITERIA)
    X = _make_data(1)
    with pytest.raises(ValueError, match="method"):
        seqclararange(
            X, R=2, sample_size=12, kvals=[2], method="Crisp", seqdist_args={"method": "HAM"}
        )
    out = seqclararange(
        X,
        R=2,
        sample_size=12,
        kvals=[2],
        method="c",
        seqdist_args={"method": "HAM"},
        random_state=1,
    )
    assert out["clara"][2]["method"] == "crisp"


# --------------------------------------------------------------------------- L22


def test_l22_wcfuzzyrange_pcmdd_runs_several_k_with_one_eta_per_k():
    D, w, _ = _fcmdd_case()
    eta = {2: np.array([0.4, 0.5]), 3: np.array([0.4, 0.5, 0.6])}
    both = wcFuzzyRange(D, [2, 3], method="PCMdd", eta=eta, weights=w, random_state=5)
    for k in (2, 3):
        single = wcFuzzyRange(D, [k], method="PCMdd", eta=eta[k], weights=w, random_state=5)
        np.testing.assert_array_equal(both["medoids"][f"cluster{k}"].shape, (k,))
        assert single["memb"]["cluster%d" % k].shape == both["memb"]["cluster%d" % k].shape
    with pytest.raises(ValueError, match="one eta per k"):
        wcFuzzyRange(D, [2, 3], method="PCMdd", eta=np.array([0.4, 0.5]), weights=w)


# --------------------------------------------------------------------------- L23 / L61


def _fuzzy_plot_case():
    from traminex import seqdef

    rng = np.random.default_rng(3)
    X = rng.integers(0, 3, size=(12, 6))
    U = rng.dirichlet([1, 1, 1], size=12)
    U[:, 2] = np.minimum(U[:, 2], 0.2)
    U = U / U.sum(axis=1, keepdims=True)
    return seqdef(X), U


def test_l23_groups_emptied_by_the_threshold_get_no_panel():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seq, U = _fuzzy_plot_case()
    assert U[:, 2].max() < 0.5
    prepared = _prepare_fuzzyseqplot_data(seq, U, membership_threashold=0.5)
    assert prepared["group_levels"] == (1, 2)
    for plot_type in ("i", "d"):
        figure, axes = fuzzyseqplot(seq, U, membership_threashold=0.5, type=plot_type)
        assert [axis.get_title() for axis in np.atleast_1d(axes)] == ["1", "2"]
        plt.close(figure)


def test_l23_panels_follow_rs_group_level_order(r_parity_session):
    import pandas as pd

    seq, U = _fuzzy_plot_case()
    names = ["C10", "C2", "C1"]
    expected = [
        str(level).strip()
        for level in r_parity_session.r("levels(TraMineR:::group(c('C10', 'C2', 'C1')))")
    ]
    assert expected == ["C1", "C10", "C2"]
    prepared = _prepare_fuzzyseqplot_data(seq, pd.DataFrame(U, columns=names))
    assert list(prepared["group_levels"]) == expected
    # Integer labels beyond nine sort as R's pasted strings do.
    wide = np.full((12, 11), 1.0 / 11.0)
    prepared = _prepare_fuzzyseqplot_data(seq, wide)
    r_levels = [
        int(str(level).strip()) for level in r_parity_session.r("levels(TraMineR:::group(1:11))")
    ]
    assert list(prepared["group_levels"]) == r_levels


def test_l61_membership_threshold_spelling_is_an_alias():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seq, U = _fuzzy_plot_case()
    figure, axes = fuzzyseqplot(seq, U, membership_threshold=0.5, type="d")
    assert [axis.get_title() for axis in np.atleast_1d(axes)] == ["1", "2"]
    plt.close(figure)
    with pytest.raises(TypeError, match=r"fuzzyseqplot\(\).*membership_threashold"):
        fuzzyseqplot(seq, U, membership_threashold=0.3, membership_threshold=0.5, type="d")


# --------------------------------------------------------------------------- L24


def test_l24_zero_denominator_ari_is_nan_like_r(r_parity_session):
    labels = np.arange(4)
    r_ari = float(
        np.asarray(r_parity_session.r("WeightedCluster:::adjustedRandIndex(as.table(diag(4)))"))[0]
    )
    assert np.isnan(r_ari)
    out = stability_metrics(labels, [labels, np.array([0, 0, 1, 1])])
    assert np.isnan(out["arimatrix"][0, 0])
    # R: ari08 <- sum(arimatrix[, 1] >= 0.8), which is NA once any ARI is NaN.
    assert np.isnan(out["ARI>0.8"])
    assert out["JC>0.8"] == 1


# --------------------------------------------------------------------------- L25


@pytest.mark.parametrize("m", [1.0, 0.5, -2.0])
def test_l25_seqclararange_hncdd_accepts_any_finite_m_like_fcmdd(m):
    X = _make_data(3)
    common = dict(
        R=2,
        sample_size=30,
        kvals=[3],
        method="hncdd",
        dnoise=2.0,
        seqdist_args={"method": "HAM"},
        random_state=4,
    )
    reference = seqclararange(X, m=1.5, **common)
    observed = seqclararange(X, m=m, **common)
    np.testing.assert_array_equal(
        observed["clustering"]["cluster3"], reference["clustering"]["cluster3"]
    )
    np.testing.assert_array_equal(
        np.column_stack(list(observed["stats"].values())),
        np.column_stack(list(reference["stats"].values())),
    )
    with pytest.raises(ValueError, match="finite"):
        seqclararange(X, m=float("inf"), **common)


# --------------------------------------------------------------------------- OBS-1


@pytest.mark.parametrize("norm", ["none", "maxlength"])
def test_obs1_replaying_rs_own_draw_gives_rs_medoids(r_parity_session, norm):
    """OBS-1: the 12-case OM run differed only because R and Python drew different subsamples.

    With R = 1 and sample.size = N drawn with replacement, a draw covers about
    two thirds of the cases. Replaying R's recorded draw, Python returns R's
    medoids and average distance (audit/whole-codebase-fix-2026-11-22/probe_obs1.log).
    """
    rng = np.random.default_rng(7)
    X = np.unique(rng.integers(1, 4, size=(12, 6)), axis=0)
    n = X.shape[0]
    sm = np.full((3, 3), 2.0)
    np.fill_diagonal(sm, 0.0)
    r_parity_session._assign_matrix("oX", X.astype(float))
    out = r_parity_session.r(f"""local({{
          storage.mode(oX) <- 'integer'
          s <- suppressMessages(TraMineR::seqdef(oX))
          sm <- matrix(2, 3, 3); diag(sm) <- 0
          draws <- list()
          orig <- base::sample.int
          unlockBinding('sample.int', baseenv())
          assign('sample.int', function(n, size, replace=FALSE, prob=NULL, ...) {{
            x <- orig(n, size, replace, prob, ...)
            if (!is.null(prob)) draws[[length(draws) + 1]] <<- x
            x }}, envir=baseenv())
          lockBinding('sample.int', baseenv())
          on.exit({{ unlockBinding('sample.int', baseenv());
                     assign('sample.int', orig, envir=baseenv());
                     lockBinding('sample.int', baseenv()) }})
          set.seed(1)
          res <- suppressMessages(WeightedCluster::seqclararange(s, R=1, sample.size={n}, kvals=2,
            seqdist.args=list(method='OM', indel=1.5, sm=sm, norm='{norm}')))
          ac <- WeightedCluster::wcAggregateCases(s)
          list(draw=draws[[1]], agg=ac$aggIndex, med=res$clara[[1]]$medoids,
               avg=res$stats[1, 'Avg dist'])
        }})""")
    draw_agg_1b = np.array(out[0], dtype=int)
    agg_1b = np.array(out[1], dtype=int)
    r_medoids = sorted(int(v) - 1 for v in out[2])
    r_avg = float(np.array(out[3])[0])
    original_rows = agg_1b[draw_agg_1b - 1] - 1
    assert len(set(original_rows.tolist())) < n
    py_agg = np.asarray(wcAggregateCases(X)["aggIndex"], dtype=int)
    position = {int(row): i for i, row in enumerate(py_agg)}
    replay = np.array([[position[int(row)] for row in original_rows]])
    py = seqclararange(
        X - 1,
        R=1,
        sample_size=n,
        kvals=[2],
        seqdist_args={"method": "OM", "indel": 1.5, "sm": sm, "norm": norm},
        replay_samples=replay,
        random_state=1,
    )
    assert sorted(int(v) for v in py["clara"][2]["medoids"]) == r_medoids
    # Python's Avg dist uses aggregate analysis weights (declared), R's the probabilities.
    assert float(np.asarray(py["stats"]["Avg dist"])[0]) / n == pytest.approx(r_avg, abs=1e-12)
