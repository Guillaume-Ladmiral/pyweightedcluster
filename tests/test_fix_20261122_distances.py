"""Regressions for the 2026-11-22 integrated audit, slice A (distances).

H1  -- variable-length sequences: the void (end-of-sequence) code must be deleted
       before a distance, as TraMineR's ``seqdist`` does, in ``seqclararange`` and
       ``bootclustrange``.
M1  -- R ``maxlength`` normalization: OM divides by length x indel, HAM by length
       x the largest substitution cost, DHD by its maximum distance.
L20 -- unsupported R norms and named substitution costs fail with messages that
       name the accepted forms.
L43 -- a Boolean indel is refused; a state-dependent indel vector works for OM.

The authority is live R (WeightedCluster 2.0, TraMineR 2.2-14) through the
shared ``r_parity_session`` fixture, plus traminex's public R-facing ``seqdist``.
"""

from __future__ import annotations

import numpy as np
import pytest
from traminex import seqdef, seqdist

import weightedcluster as wc
from weightedcluster._seqdist import (
    normalize_seqdist_config,
    sequences_distance,
    sequences_distance_between,
)

from .r_parity_utils import canonical_partition

# Six trajectories of lengths 2 to 4; ``None`` marks the end of a sequence.
VOID_ROWS = [
    ["a", "b", None, None],
    ["a", "b", "c", None],
    ["a", "b", "c", "c"],
    ["b", "c", None, None],
    ["a", "a", "b", "c"],
    ["c", "c", None, None],
]
R_VOID_ROWS = (
    'rbind(c("a","b",NA,NA), c("a","b","c",NA), c("a","b","c","c"), '
    'c("b","c",NA,NA), c("a","a","b","c"), c("c","c",NA,NA))'
)
# The equal-length control: the same rows with their last state repeated.
EQUAL_ROWS = [[row[i] if row[i] is not None else row[1] for i in range(4)] for row in VOID_ROWS]
R_EQUAL_ROWS = (
    'rbind(c("a","b","b","b"), c("a","b","c","b"), c("a","b","c","c"), '
    'c("b","c","c","c"), c("a","a","b","c"), c("c","c","c","c"))'
)


def _sts(rows):
    return seqdef(np.array(rows, dtype=object), alphabet=["a", "b", "c"])


def _r_matrix(session, expression: str) -> np.ndarray:
    values = np.asarray(session.r(f"as.numeric(as.matrix({expression}))"), dtype=float)
    nrow = int(session.r(f"nrow(as.matrix({expression}))")[0])
    return values.reshape((nrow, -1), order="F")


def _r_seqclararange_full_sample(session, rows_expr: str, seqdist_args: str, n: int) -> dict:
    """Run installed R seqclararange with its one CLARA draw replayed as 1..n."""
    session.r(f"""
        wc_fix_h1 <- local({{
          suppressMessages(library(WeightedCluster)); suppressMessages(library(TraMineR))
          sts <- suppressMessages(seqdef({rows_expr}, alphabet=c("a","b","c")))
          orig <- base::sample.int
          old_plan <- future::plan(future::sequential)
          on.exit(future::plan(old_plan), add=TRUE)
          unlockBinding("sample.int", baseenv())
          assign("sample.int", function(n, size, replace=FALSE, prob=NULL, ...) {{
            if (!is.null(prob)) return(seq_len({n}))
            orig(n, size, replace, prob, ...)
          }}, envir=baseenv())
          lockBinding("sample.int", baseenv())
          res <- tryCatch(
            suppressMessages(seqclararange(sts, R=1, sample.size={n}, kvals=2,
                                           seqdist.args={seqdist_args})),
            finally={{
              unlockBinding("sample.int", baseenv())
              assign("sample.int", orig, envir=baseenv())
              lockBinding("sample.int", baseenv())
            }})
          list(medoids=as.integer(res$clara[[1]]$medoids),
               avg=as.numeric(res$stats[1, "Avg dist"]),
               clustering=as.integer(res$clustering[, 1]))
        }})
    """)
    out = {
        "medoids_0b": np.asarray(session.r("wc_fix_h1$medoids"), dtype=int) - 1,
        "avg": float(session.r("wc_fix_h1$avg")[0]),
        "clustering": np.asarray(session.r("wc_fix_h1$clustering"), dtype=int),
    }
    session.r("rm(wc_fix_h1)")
    return out


# --------------------------------------------------------------------------- H1


def test_h1_adapter_deletes_void_like_traminex_seqdist():
    sts = _sts(VOID_ROWS)
    expected = np.asarray(seqdist(sts, method="LCS"), dtype=float)
    observed = sequences_distance(sts.data, metric="LCS", norm="none", void=sts.void_code)
    np.testing.assert_array_equal(observed, expected)
    between = sequences_distance_between(
        sts.data, sts.data[[4, 5]], metric="LCS", norm="none", void=sts.void_code
    )
    np.testing.assert_array_equal(between, expected[:, [4, 5]])


def test_h1_bootclustrange_replicate_and_baseline_distances_delete_void(r_parity_session):
    sts = _sts(VOID_ROWS)
    labels = np.array([1, 1, 1, 2, 1, 2])
    result = wc.bootclustrange(
        {"cluster2": labels},
        sts,
        seqdist_args={"method": "LCS"},
        R=1,
        sample_size=6,
        sampling="random",
        replay_samples=np.array([[0, 1, 2, 3, 4, 5]]),
    )
    r_distance = _r_matrix(
        r_parity_session,
        f"suppressMessages(seqdist(suppressMessages(seqdef({R_VOID_ROWS}, "
        "alphabet=c('a','b','c'))), method='LCS'))",
    )
    # The audit's cited pair: <a,b> against <a,a,b,c> has LCS distance 2 in R.
    assert r_distance[0, 4] == 2.0
    replicate = np.asarray(result.additions["distances"][0], dtype=float)
    np.testing.assert_array_equal(replicate, r_distance)
    expected_baseline = wc.as_clustrange({"cluster2": labels}, diss=r_distance)["stats"]
    baseline = result.additions["baseline_stats"]
    for column in ("PBC", "HG", "ASW"):
        np.testing.assert_allclose(
            np.asarray(baseline[column], dtype=float),
            np.asarray(expected_baseline[column], dtype=float),
            rtol=0,
            atol=1e-12,
        )


def test_h1_bootclustrange_equal_length_control_is_unchanged():
    sts = _sts(EQUAL_ROWS)
    result = wc.bootclustrange(
        {"cluster2": np.array([1, 1, 1, 2, 1, 2])},
        sts,
        seqdist_args={"method": "LCS"},
        R=1,
        sample_size=6,
        sampling="random",
        replay_samples=np.array([[0, 1, 2, 3, 4, 5]]),
    )
    np.testing.assert_array_equal(
        np.asarray(result.additions["distances"][0], dtype=float),
        np.asarray(seqdist(np.asarray(sts.data), method="LCS"), dtype=float),
    )


@pytest.mark.parametrize(
    "rows, rows_expr",
    [(VOID_ROWS, R_VOID_ROWS), (EQUAL_ROWS, R_EQUAL_ROWS)],
    ids=["variable-length", "equal-length-control"],
)
def test_h1_seqclararange_matches_live_r_on_void_bearing_sequences(
    r_parity_session, rows, rows_expr
):
    sts = _sts(rows)
    expected = _r_seqclararange_full_sample(
        r_parity_session, rows_expr, "list(method='LCS')", len(rows)
    )
    result = wc.seqclararange(
        sts,
        R=1,
        sample_size=len(rows),
        kvals=[2],
        seqdist_args={"method": "LCS"},
        replay_samples=np.array([list(range(len(rows)))]),
        keep_diss=True,
    )
    clara = list(result["clara"].values())[0]
    medoids = np.asarray(clara["medoids"], dtype=int).reshape(-1)
    np.testing.assert_array_equal(medoids, expected["medoids_0b"])
    # Python's criteria use aggregate weights (declared): R's mean times n.
    assert float(np.asarray(result["stats"]["Avg dist"])[0]) == pytest.approx(
        expected["avg"] * len(rows), abs=1e-12
    )
    assert canonical_partition(np.asarray(result["clustering"]["cluster2"])) == (
        canonical_partition(expected["clustering"])
    )
    true_distance = np.asarray(seqdist(sts, method="LCS"), dtype=float)
    np.testing.assert_array_equal(np.asarray(clara["diss"], dtype=float), true_distance[:, medoids])


# --------------------------------------------------------------------------- M1

M1_ROWS = np.array(
    [[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1], [0, 1, 0, 1, 0, 1], [0, 0, 1, 1, 2, 2]],
    dtype=int,
)
R_M1_ROWS = "matrix(c(0,0,0,0,0,0, 1,1,1,1,1,1, 0,1,0,1,0,1, 0,0,1,1,2,2), nrow=4, byrow=TRUE)"


def _r_m1_distance(session, args: str) -> np.ndarray:
    return _r_matrix(
        session,
        f"suppressMessages(seqdist(suppressMessages(seqdef({R_M1_ROWS})), {args}))",
    )


@pytest.mark.parametrize("indel", [1.0, 1.5, 3.0])
def test_m1_om_maxlength_divides_by_length_times_indel_like_r(r_parity_session, indel):
    expected = _r_m1_distance(
        r_parity_session,
        f"method='OM', indel={indel}, sm=matrix(c(0,2,2,2,0,2,2,2,0), 3), norm='maxlength'",
    )
    observed = sequences_distance(
        M1_ROWS, metric="OM", indel=indel, substitution_costs=2.0, norm="maxlength"
    )
    np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-12)
    assert observed.max() == pytest.approx(12.0 / (6.0 * indel))
    between = sequences_distance_between(
        M1_ROWS, M1_ROWS[[1, 3]], metric="OM", indel=indel, substitution_costs=2.0, norm="maxlength"
    )
    np.testing.assert_allclose(between, expected[:, [1, 3]], rtol=0, atol=1e-12)


def test_m1_lcs_maxlength_matches_r(r_parity_session):
    expected = _r_m1_distance(r_parity_session, "method='LCS', norm='maxlength'")
    observed = sequences_distance(M1_ROWS, metric="LCS", norm="maxlength")
    np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-12)


def test_m1_ham_and_dhd_maxlength_divide_by_their_maximum_distance_like_r(r_parity_session):
    sm = np.array([[0.0, 1.0, 3.0], [1.0, 0.0, 2.0], [3.0, 2.0, 0.0]])
    r_parity_session.r("wc_fix_m1_sm <- matrix(c(0,1,3, 1,0,2, 3,2,0), 3, byrow=TRUE)")
    expected_ham = _r_m1_distance(
        r_parity_session, "method='HAM', sm=wc_fix_m1_sm, norm='maxlength'"
    )
    observed_ham = sequences_distance(
        M1_ROWS, metric="HAM", substitution_costs=sm, norm="maxlength"
    )
    np.testing.assert_allclose(observed_ham, expected_ham, rtol=0, atol=1e-12)
    # DHD: one cost matrix per position, scaled so the per-position maxima differ.
    layers = np.stack([sm * (1.0 + t / 2.0) for t in range(6)])
    r_parity_session.r(
        "wc_fix_m1_dhd <- array(unlist(lapply(0:5, function(t) wc_fix_m1_sm * (1 + t/2))), "
        "dim=c(3, 3, 6))"
    )
    expected_dhd = _r_m1_distance(
        r_parity_session, "method='DHD', sm=wc_fix_m1_dhd, norm='maxlength'"
    )
    observed_dhd = sequences_distance(
        M1_ROWS, metric="DHD", substitution_costs=layers, norm="maxlength"
    )
    np.testing.assert_allclose(observed_dhd, expected_dhd, rtol=0, atol=1e-12)
    r_parity_session.r("rm(wc_fix_m1_sm, wc_fix_m1_dhd)")


def test_m1_seqclararange_none_to_maxlength_ratio_is_length_times_indel():
    rng = np.random.default_rng(7)
    X = np.unique(rng.integers(1, 4, size=(12, 6)), axis=0)
    averages = {}
    for norm in ("none", "maxlength"):
        result = wc.seqclararange(
            X,
            R=1,
            sample_size=X.shape[0],
            kvals=[2],
            seqdist_args={"method": "OM", "indel": 1.5, "sm": 2.0, "norm": norm},
            replay_samples=np.array([list(range(X.shape[0]))]),
        )
        averages[norm] = float(np.asarray(result["stats"]["Avg dist"])[0])
    # R: 4.833333 / 0.537037 = 9 = L * indel (E/verify/vp06_clara_e2e.log).
    assert averages["none"] / averages["maxlength"] == pytest.approx(9.0, rel=1e-12)


def test_m1_public_length_is_traminex_alias_of_maxlength_and_helper_form_is_kept():
    # Public seqdist_args: ``length`` is traminex.seqdist's alias of R ``maxlength``,
    # so bootclustrange (which forwards to traminex.seqdist) and the seqclararange
    # family give it one meaning.
    # OM needs explicit costs, as in R (2026-11-22 fix cycle, NEW-25).
    om = {"method": "OM", "sm": 2.0}
    assert normalize_seqdist_config({**om, "norm": "length"})["norm"] == "maxlength"
    assert normalize_seqdist_config({**om, "normalize": True})["norm"] == "maxlength"
    # The private helper's historical ``normalize=True`` (low-level length) form is kept.
    observed = sequences_distance(
        M1_ROWS, metric="OM", indel=1.5, substitution_costs=2.0, norm="length"
    )
    raw = sequences_distance(M1_ROWS, metric="OM", indel=1.5, substitution_costs=2.0, norm="none")
    np.testing.assert_allclose(observed, raw / 6.0, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(
        observed,
        sequences_distance(M1_ROWS, metric="OM", indel=1.5, substitution_costs=2.0, normalize=True),
    )


# --------------------------------------------------------------------------- L20 / L43


@pytest.mark.parametrize("norm", ["gmean", "maxdist", "YujianBo", "auto"])
def test_l20_unsupported_r_norms_are_refused_with_the_accepted_forms(norm):
    with pytest.raises(ValueError, match="none, length or maxlength"):
        normalize_seqdist_config({"method": "OM", "norm": norm})
    X = np.array([[0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 0]])
    with pytest.raises(ValueError, match="none, length or maxlength"):
        wc.seqclararange(
            X, R=1, sample_size=4, kvals=[2], seqdist_args={"method": "OM", "norm": norm}
        )


@pytest.mark.parametrize("named", ["CONSTANT", "TRATE"])
def test_l20_named_costs_in_seqclararange_fail_with_the_accepted_forms(named):
    X = np.array([[0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 0]])
    with pytest.raises(ValueError, match="numeric scalar") as excinfo:
        wc.seqclararange(
            X, R=1, sample_size=4, kvals=[2], seqdist_args={"method": "OM", "sm": named}
        )
    assert "could not convert" not in str(excinfo.value)
    assert named in str(excinfo.value)


def test_l43_boolean_indel_is_refused():
    with pytest.raises(ValueError, match="Boolean"):
        normalize_seqdist_config({"method": "OM", "indel": True})


def test_l43_state_dependent_indel_vector_matches_r(r_parity_session):
    indel = np.array([1.0, 2.0, 0.5])
    expected = _r_m1_distance(
        r_parity_session,
        "method='OM', indel=c(1, 2, 0.5), sm=matrix(c(0,2,2,2,0,2,2,2,0), 3), norm='none'",
    )
    config = normalize_seqdist_config({"method": "OM", "indel": indel, "sm": 2.0})
    observed = sequences_distance(
        M1_ROWS, metric="OM", indel=config["indel"], substitution_costs=2.0, norm="none"
    )
    np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-12)
    expected_norm = _r_m1_distance(
        r_parity_session,
        "method='OM', indel=c(1, 2, 0.5), sm=matrix(c(0,2,2,2,0,2,2,2,0), 3), norm='maxlength'",
    )
    observed_norm = sequences_distance(
        M1_ROWS, metric="OM", indel=indel, substitution_costs=2.0, norm="maxlength"
    )
    np.testing.assert_allclose(observed_norm, expected_norm, rtol=0, atol=1e-12)


def test_l43_vector_indel_for_omspell_names_the_limitation():
    with pytest.raises(ValueError, match="vector indel"):
        normalize_seqdist_config({"method": "OMSPELL", "indel": [1.0, 2.0]})


# --------------------------------------------------------------------------- review R1-1


def _wide_stslist():
    import pandas as pd
    from traminex import seqdef

    rng = np.random.default_rng(1)
    rows = rng.choice(["a", "b", "c"], size=(20, 4)).tolist()
    return seqdef(pd.DataFrame([row + [None] for row in rows])), rows


@pytest.mark.parametrize("method", ["HAM", "DHD"])
@pytest.mark.parametrize("norm", ["none", "maxlength"])
def test_r1_1_fixed_position_metrics_accept_equal_lengths_stored_wider(
    r_parity_session, method, norm
):
    """Review R1-1: HAM/DHD on an STSList stored one column wider than its sequences."""
    from weightedcluster._seqdist import sequences_distance

    sts, rows = _wide_stslist()
    assert sts.void_code is not None and sts.data.shape == (20, 5)
    unit = np.repeat((1.0 - np.eye(3))[None], 5, axis=0)  # (T, S, S), stored width 5
    costs = unit if method == "DHD" else None
    observed = sequences_distance(
        np.asarray(sts.data),
        metric=method,
        norm=norm,
        void=int(sts.void_code),
        substitution_costs=costs,
    )
    r_parity_session._assign_matrix(
        "r11", np.array([[ord(c) - 96 for c in row] for row in rows], dtype=float)
    )
    expected = np.array(
        r_parity_session.r(
            "local({ m <- matrix(letters[r11], nrow(r11)); m <- cbind(m, NA); "
            "s <- suppressMessages(TraMineR::seqdef(m)); "
            + ("sm <- array(1 - diag(3), c(3, 3, 5)); " if method == "DHD" else "sm <- NULL; ")
            + f"suppressMessages(TraMineR::seqdist(s, method='{method}', norm='{norm}', sm=sm)) }})"
        ),
        dtype=float,
        copy=True,
    )
    np.testing.assert_allclose(observed, expected, rtol=0.0, atol=1e-12)
    out = wc.seqclararange(
        sts,
        R=2,
        sample_size=12,
        kvals=[2],
        seqdist_args=(
            {"method": method, "norm": norm}
            if costs is None
            else {"method": method, "norm": norm, "sm": costs}
        ),
        random_state=1,
    )
    assert len(out["clara"][2]["medoids"]) == 2


@pytest.mark.parametrize("method", ["HAM", "DHD"])
def test_r1_1_different_lengths_stop_with_rs_message(method):
    import pandas as pd
    from traminex import seqdef

    from weightedcluster._seqdist import sequences_distance

    sts = seqdef(
        pd.DataFrame([["a", "b", "c", None], ["a", "b", None, None], ["b", "b", "c", None]])
    )
    with pytest.raises(
        ValueError, match=f"^{method} is not defined for sequences of different length$"
    ):
        sequences_distance(
            np.asarray(sts.data), metric=method, norm="none", void=int(sts.void_code)
        )


def test_new4_dhd_without_explicit_costs_is_refused_in_the_clara_family(r_parity_session):
    """NEW-4: R's DHD default costs are data-fitted (TRATE), refitted per subsample."""
    same = bool(
        np.asarray(
            r_parity_session.r(
                "local({ s <- suppressMessages(TraMineR::seqdef(rbind(c('a','b','c'), "
                "c('a','c','c'), c('b','b','a'), c('a','b','a')))); "
                "isTRUE(all.equal(suppressMessages(TraMineR::seqdist(s, method='DHD')), "
                "suppressMessages(TraMineR::seqdist(s, method='DHD', sm='TRATE')))) })"
            )
        )[0]
    )
    assert same
    X = np.array([[0, 1, 2], [0, 2, 2], [1, 1, 0], [0, 1, 0]] * 3)
    with pytest.raises(ValueError, match="DHD needs explicit substitution costs"):
        wc.seqclararange(X, R=2, sample_size=8, kvals=[2], seqdist_args={"method": "DHD"})
    costs = np.repeat((1.0 - np.eye(3))[None], 3, axis=0)
    out = wc.seqclararange(
        X,
        R=2,
        sample_size=8,
        kvals=[2],
        seqdist_args={"method": "DHD", "sm": costs},
        random_state=1,
    )
    assert len(out["clara"][2]["medoids"]) == 2


def test_new5_string_indel_is_refused_like_r(r_parity_session):
    from weightedcluster._seqdist import normalize_seqdist_config

    message = str(
        r_parity_session.r(
            "local({ s <- suppressMessages(TraMineR::seqdef(rbind(c('a','b'), c('b','a')))); "
            "tryCatch({ TraMineR::seqdist(s, method='OM', indel='1', sm='CONSTANT'); 'no error' }, "
            "error=function(e) conditionMessage(e)) })"
        )[0]
    )
    assert "invalid type" in message
    with pytest.raises(ValueError, match="must be numeric"):
        normalize_seqdist_config({"method": "OM", "indel": "1"})
