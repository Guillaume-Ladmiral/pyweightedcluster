"""Regressions for the 2026-11-22 integrated audit, slice B (``clustassoc``).

H2  -- the model follows the covariate's meaning, not its storage dtype: a
       pandas categorical selects R's factor model, real numbers in an object
       array or a list with ``None`` select R's numeric model with missing
       values dropped, and a date is numeric in the discrepancy part and
       categorical in BIC, exactly as R's ``clustassoc`` treats a ``Date``.
L38 -- a condensed (dist-style) dissimilarity vector is accepted, as R accepts a
       ``dist`` object.

The authority is live R (WeightedCluster 2.0) through ``r_parity_session``.
Discrepancy terms and ``lm`` BIC agree to round-off; factor BIC is the converged
multinomial likelihood, which R's ``nnet::multinom`` reaches within its default
``reltol`` (documented in docs/R_MIGRATION_GUIDE.md, at most 3.2e-6 above Python
on 60 random cases), hence the 1e-5 bound for factor BIC only.
"""

from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import squareform

from weightedcluster import clustassoc

POSITION = np.array([0, 0.1, 0.4, 0.7, 1.2, 1.5, 1.9, 2.4, 3.0, 3.3, 3.9, 4.4])
GROUP = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0])
D = np.abs(POSITION[:, None] - POSITION[None, :]) + 0.15 * (GROUP[:, None] != GROUP[None, :])
LABELS2 = np.repeat([1, 2], 6)
LABELS3 = np.repeat([1, 2, 3], 4)
CLUSTRANGE = {
    "kvals": [2, 3],
    "clustering": {"cluster2": LABELS2, "cluster3": LABELS3},
    "stats": {"PBC": [0.0, 0.0], "HG": [0.0, 0.0], "HGSD": [0.0, 0.0]},
}
FACTOR_VALUES = [0, 0, 1, 1, 2, 2, 0, 1, 1, 2, 2, 2]
NUMERIC_VALUES = [0.0, 0.2, 0.1, 0.4, 1.1, 1.0, 1.3, 1.4, 2.2, 2.0, 2.3, 2.4]
DAY_OFFSETS = [0, 3, 1, 9, 12, 10, 15, 14, 30, 22, 31, 40]


def _r_table(session, covar_expr: str) -> np.ndarray:
    values = ",".join(repr(float(v)) for v in D.ravel(order="F"))
    session.r(f"""
        wc_fix_ca <- local({{
          suppressMessages(library(WeightedCluster))
          D <- matrix(c({values}), nrow=12)
          cr <- list(clustering=data.frame(cluster2=rep(1:2, each=6), cluster3=rep(1:3, each=4)),
                     stats=data.frame(PBC=c(0,0), HG=c(0,0), HGSD=c(0,0)), kvals=2:3)
          class(cr) <- c("clustrange", "list")
          covar <- {covar_expr}
          res <- suppressWarnings(clustassoc(cr, D, covar))
          cbind(res$Unaccounted, res$Remaining, res$BIC)
        }})
    """)
    out = np.asarray(session.r("as.numeric(wc_fix_ca)"), dtype=float).reshape((3, 3), order="F")
    session.r("rm(wc_fix_ca)")
    return out


def _python_table(result) -> np.ndarray:
    return np.column_stack([result["Unaccounted"], result["Remaining"], result["BIC"]])


def _assert_matches(
    actual: np.ndarray, expected: np.ndarray, *, factor_bic: bool, covar=None
) -> None:
    np.testing.assert_allclose(actual[:, :2], expected[:, :2], rtol=0, atol=1e-10)
    if not factor_bic:
        np.testing.assert_allclose(actual[:, 2], expected[:, 2], rtol=0, atol=1e-8)
        return
    # Factor BIC: Python reports the converged multinomial likelihood; R's
    # nnet::multinom stops at its default reltol, so R's BIC is never lower and is
    # higher by at most 3.2e-6, or 2.4e-3 when a cluster lacks a covariate
    # category (60 random cases, docs/R_MIGRATION_GUIDE.md; pinned in
    # tests/test_r_parity_clustassoc.py).
    categories = [str(v) for v in pd.Series(np.asarray(covar, dtype=object)).dropna()]
    levels = set(categories)
    for row, labels in enumerate((None, LABELS2, LABELS3)):
        empty = labels is not None and any(
            set(np.asarray(categories)[labels == c]) != levels for c in np.unique(labels)
        )
        gap = expected[row, 2] - actual[row, 2]
        assert -1e-9 <= gap <= (2.4e-3 if empty else 3.2e-6), (row, gap)


def _call(covar):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return clustassoc(CLUSTRANGE, D, covar)


@pytest.mark.parametrize(
    "covar",
    [
        pd.Categorical(FACTOR_VALUES),
        pd.Series(FACTOR_VALUES, dtype="category"),
        pd.Categorical(np.asarray(FACTOR_VALUES, dtype=float)),
    ],
    ids=["Categorical-int", "categorical-Series", "Categorical-float"],
)
def test_h2_numeric_valued_categorical_selects_the_factor_model_like_r(r_parity_session, covar):
    expected = _r_table(r_parity_session, f"factor(c({','.join(map(str, FACTOR_VALUES))}))")
    _assert_matches(_python_table(_call(covar)), expected, factor_bic=True, covar=FACTOR_VALUES)
    # Control: the same labels as strings already followed R's factor model.
    strings = np.asarray([str(v) for v in FACTOR_VALUES])
    _assert_matches(_python_table(_call(strings)), expected, factor_bic=True, covar=strings)


@pytest.mark.parametrize(
    "build",
    [
        lambda values: np.asarray(values, dtype=object),
        lambda values: pd.Series(values, dtype=object),
        lambda values: list(values),
        lambda values: pd.array([None if v is None else v for v in values], dtype="Float64"),
    ],
    ids=["object-ndarray", "object-Series", "list", "nullable-Float64"],
)
@pytest.mark.parametrize("missing", [False, True], ids=["complete", "with-None"])
def test_h2_numbers_in_object_containers_select_the_numeric_model_like_r(
    r_parity_session, build, missing
):
    values: list[object] = list(NUMERIC_VALUES)
    r_values = [repr(v) for v in NUMERIC_VALUES]
    if missing:
        values[3] = None
        r_values[3] = "NA"
    expected = _r_table(r_parity_session, f"c({','.join(r_values)})")
    _assert_matches(_python_table(_call(build(values))), expected, factor_bic=False)
    # Control: the float64 array (NaN for missing) already followed R.
    control = np.asarray([np.nan if v is None else v for v in values], dtype=float)
    _assert_matches(_python_table(_call(control)), expected, factor_bic=False)


@pytest.mark.parametrize(
    "build",
    [
        lambda: pd.Series(pd.Timestamp("2020-01-01") + pd.to_timedelta(DAY_OFFSETS, unit="D")),
        lambda: [dt.date(2020, 1, 1) + dt.timedelta(days=d) for d in DAY_OFFSETS],
        lambda: np.datetime64("2020-01-01") + np.asarray(DAY_OFFSETS).astype("timedelta64[D]"),
    ],
    ids=["Timestamp-Series", "date-list", "datetime64"],
)
def test_h2_dates_are_numeric_in_the_discrepancy_and_categorical_in_bic_like_r(
    r_parity_session, build
):
    expected = _r_table(
        r_parity_session, f"as.Date('2020-01-01') + c({','.join(map(str, DAY_OFFSETS))})"
    )
    _assert_matches(
        _python_table(_call(build())),
        expected,
        factor_bic=True,
        covar=[str(d) for d in DAY_OFFSETS],
    )


def test_h2_strings_and_booleans_stay_categorical(r_parity_session):
    strings = ["a", "a", "b", "a", "b", "b", "a", "b", "a", "b", "b", "b"]
    expected = _r_table(r_parity_session, "c(" + ",".join(f"'{s}'" for s in strings) + ")")
    _assert_matches(
        _python_table(_call(np.asarray(strings, dtype=object))),
        expected,
        factor_bic=True,
        covar=strings,
    )
    flags = [s == "b" for s in strings]
    expected_logical = _r_table(
        r_parity_session, "c(" + ",".join("TRUE" if f else "FALSE" for f in flags) + ")"
    )
    _assert_matches(_python_table(_call(flags)), expected_logical, factor_bic=True, covar=flags)


def test_l38_condensed_dissimilarity_is_accepted_like_r_dist(r_parity_session):
    expected = _r_table(r_parity_session, f"c({','.join(repr(v) for v in NUMERIC_VALUES)})")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        actual = clustassoc(CLUSTRANGE, squareform(D), np.asarray(NUMERIC_VALUES))
    _assert_matches(_python_table(actual), expected, factor_bic=False)
    # A vector of the wrong length is still refused with R's message.
    with pytest.raises(ValueError, match="dissimilarity matrix or a dist object"):
        clustassoc(CLUSTRANGE, np.arange(5.0), np.asarray(NUMERIC_VALUES))


def test_review_r1_3_integer_categories_with_a_missing_value_have_no_empty_levels():
    """Review R1-3: np.asarray turned integer categories into '1.0' labels when NaN is present."""
    from weightedcluster import wcKMedRange

    rng = np.random.default_rng(3)
    x = rng.normal(size=12)
    D = np.abs(x[:, None] - x[None, :])
    cr = wcKMedRange(D, kvals=[2, 3])
    values = [1, 2, 3] * 3 + [1, 2, None]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        integer = clustassoc(cr, D, pd.Categorical(values))
    assert not [w for w in caught if "is empty" in str(w.message)]
    strings = clustassoc(cr, D, pd.Categorical([None if v is None else str(v) for v in values]))
    for column in ("Unaccounted", "Remaining", "BIC"):
        np.testing.assert_allclose(integer[column], strings[column], rtol=0.0, atol=1e-12)
