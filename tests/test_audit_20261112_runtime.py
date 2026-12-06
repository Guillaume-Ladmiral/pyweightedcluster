from __future__ import annotations

import importlib

import numpy as np
import pytest

from weightedcluster import seqclararange, wcAggregateCases
from weightedcluster._seqdist import sequences_distance, sequences_distance_between


def _sequences():
    distinct = np.random.default_rng(20261112).integers(0, 3, (16, 12))
    return np.vstack([distinct, distinct[:2]])


@pytest.mark.parametrize("m", [1.25, 1.5, 2.5])
def test_clara_hncdd_full_memberships_are_hard_nearest_noise_assignments(m):
    X = _sequences()
    out = seqclararange(
        X,
        R=1,
        sample_size=8,
        kvals=[2],
        seqdist_args={"method": "HAM"},
        method="hncdd",
        dnoise=3.0,
        m=m,
        keep_diss=True,
        random_state=20261112,
    )
    info = out["clara"][2]
    # Unit-cost HAM gives an independent expectation, including noise ties.
    distances = np.count_nonzero(X[:, None, :] != X[info["medoids"]][None, :, :], axis=2)
    augmented = np.column_stack([distances, np.full(len(X), 3.0)])
    expected = np.eye(3)[np.argmin(augmented, axis=1)]
    np.testing.assert_array_equal(out["clustering"]["cluster2"], expected)
    assert info["avg_dist"] == np.min(augmented, axis=1).sum()


@pytest.mark.parametrize("m", [1.5, 2.0])
def test_clara_pcmdd_full_memberships_follow_eta_without_a_noise_column(m):
    X = _sequences()
    eta = np.array([2.0, 3.0])
    out = seqclararange(
        X,
        R=1,
        sample_size=8,
        kvals=[2],
        seqdist_args={"method": "HAM"},
        method="pcmdd",
        eta=eta,
        m=m,
        keep_diss=True,
        random_state=20261112,
    )
    info = out["clara"][2]
    distances = np.count_nonzero(X[:, None, :] != X[info["medoids"]][None, :, :], axis=2)
    expected = 1.0 / (1.0 + (distances / eta) ** (1.0 / (m - 1.0)))
    np.testing.assert_allclose(out["clustering"]["cluster2"], expected, rtol=2e-15, atol=0)
    assert expected.shape == (len(X), 2)
    assert not np.allclose(expected.sum(axis=1), 1.0)
    assert np.isfinite(out["quality_stats"]["FPC"]).all()


def test_clara_pcmdd_estimates_eta_when_omitted():
    out = seqclararange(
        _sequences(),
        R=1,
        sample_size=8,
        kvals=[2],
        method="pcmdd",
        random_state=20261112,
    )
    membership = np.asarray(out["clustering"]["cluster2"])
    assert membership.shape == (18, 2)
    assert np.isfinite(membership).all()
    assert np.all((membership >= 0) & (membership <= 1))


def test_clara_pcmdd_automatic_eta_zero_scale_is_named_in_the_diagnostic():
    """A singleton initial Ward cluster makes the automatic eta scale zero.

    Four distinct binary two-position rows with ``kvals=[3]`` cut to a
    singleton initial Ward cluster, whose medoid is its own member, so the
    weighted mean member-to-medoid distance is exactly zero and PCMdd requires
    strictly positive scales. The refusal must name the automatic zero scale;
    the generic fcmdd validation message does not (supervisor qualifications
    of 2026-11-13 and 2026-11-17).
    """
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    with pytest.raises(ValueError, match="automatic eta estimation"):
        seqclararange(
            X,
            R=1,
            sample_size=4,
            kvals=[3],
            method="pcmdd",
            seqdist_args={"method": "HAM"},
            replay_samples=np.array([[0, 1, 2, 3]]),
            random_state=20261113,
        )


def test_clara_pcmdd_automatic_eta_zero_scale_positive_control():
    """Explicit positive eta fits the same sample the automatic scale refuses.

    The automatic-scale refusal is a feasibility restriction of the estimator,
    not a wrong successful result: supplying ``eta=np.ones(3)`` returns finite
    4-by-3 memberships on the identical input.
    """
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    out = seqclararange(
        X,
        R=1,
        sample_size=4,
        kvals=[3],
        method="pcmdd",
        seqdist_args={"method": "HAM"},
        eta=np.ones(3),
        replay_samples=np.array([[0, 1, 2, 3]]),
        random_state=20261113,
    )
    membership = np.asarray(out["clustering"]["cluster3"])
    assert membership.shape == (4, 3)
    assert np.isfinite(membership).all()


def test_clara_pcmdd_explicit_zero_eta_keeps_the_generic_validation_error():
    """The new diagnostic is specific to the automatic estimation path.

    An explicitly supplied zero scale still fails fcmdd's own finite-positive
    validation with its documented message rather than the automatic-scale
    diagnostic.
    """
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    with pytest.raises(ValueError, match="eta must contain finite positive values"):
        seqclararange(
            X,
            R=1,
            sample_size=4,
            kvals=[3],
            method="pcmdd",
            seqdist_args={"method": "HAM"},
            eta=np.array([1.0, 0.0, 1.0]),
            replay_samples=np.array([[0, 1, 2, 3]]),
            random_state=20261113,
        )


@pytest.mark.parametrize("metric", ["HAM", "DHD", "OM", "LCS", "OMSPELL"])
@pytest.mark.parametrize("norm", ["none", "length", "maxlength"])
@pytest.mark.parametrize("method", ["crisp", "fuzzy", "noise", "representativeness"])
def test_clara_reporting_reuses_assignment_distances_without_provider_calls(
    monkeypatch, metric, norm, method
):
    sc = importlib.import_module("weightedcluster.seqclararange")
    real_between = sc.sequences_distance_between
    calls = []

    def observe(left, right, **kwargs):
        calls.append((left.copy(), right.copy()))
        return real_between(left, right, **kwargs)

    monkeypatch.setattr(sc, "sequences_distance_between", observe)
    X = _sequences()
    extra = {"dnoise": 3.0} if method == "noise" else {}
    if method == "representativeness":
        extra["max_dist"] = 24.0
    # DHD needs explicit costs in the CLARA family since the 2026-11-22 fix cycle
    # (NEW-4: R's default DHD costs are data-fitted per subsample), and OM and
    # OMspell need them as in R (NEW-25: R's seqdist requires sm). Unit DHD costs
    # and the former implicit OM cost of 2 keep this reuse check on the same
    # distances as before.
    costs = {
        "DHD": np.repeat((1.0 - np.eye(int(X.max()) + 1))[None], X.shape[1], axis=0),
        "OM": 2.0,
        "OMSPELL": 2.0,
    }.get(metric)
    seqdist_args = {"method": metric, "norm": norm}
    if costs is not None:
        seqdist_args["sm"] = costs
    out = seqclararange(
        X,
        R=2,
        sample_size=8,
        kvals=[2],
        seqdist_args=seqdist_args,
        method=method,
        keep_diss=True,
        stability=True,
        random_state=20261112,
        **extra,
    )
    assert len(calls) == (0 if metric in {"HAM", "LCS"} else 2)
    medoids = out["clara"][2]["medoids"]
    # Public "length" is traminex's alias of R "maxlength". This expectation
    # previously rebuilt the low-level length form and a 1/T scale, which encoded
    # the normalization defect M1 of the 2026-11-22 integrated audit; R maxlength
    # itself is pinned against live R in tests/test_fix_20261122_distances.py.
    expected = real_between(
        X,
        X[medoids],
        metric=metric,
        norm="none" if norm == "none" else "maxlength",
        substitution_costs=costs,
    )
    np.testing.assert_array_equal(out["clara"][2]["diss"], expected)
    if method == "representativeness":
        np.testing.assert_array_equal(out["clustering"]["cluster2"], 1.0 - expected / 24.0)


def test_clara_family_reuses_cached_distances_with_asymmetric_costs(monkeypatch):
    sc = importlib.import_module("weightedcluster.seqclararange")
    real_between = sc.sequences_distance_between
    calls = []

    def observe(left, right, **kwargs):
        calls.append(None)
        return real_between(left, right, **kwargs)

    monkeypatch.setattr(sc, "sequences_distance_between", observe)
    X = _sequences()
    costs = np.array([[0.0, 1.0, 3.0], [2.0, 0.0, 1.0], [1.0, 2.0, 0.0]])
    with pytest.warns(UserWarning):
        out = seqclararange(
            X,
            R=2,
            sample_size=8,
            kvals=[2],
            seqdist_args={"method": "DHD", "sm": costs},
            criteria=["distance", "db", "ams"],
            keep_diss=True,
            random_state=20261112,
        )
    assert len(calls) == 2
    for criterion in ("distance", "db", "ams"):
        info = out[criterion]["clara"][2]
        with pytest.warns(UserWarning, match="Non-symmetric substitution cost matrix"):
            expected = real_between(
                X, X[info["medoids"]], metric="DHD", normalize=False, substitution_costs=costs
            )
        np.testing.assert_array_equal(info["diss"], expected)


@pytest.mark.parametrize("metric", ["HAM", "DHD", "OM", "LCS", "OMSPELL"])
@pytest.mark.parametrize("bad", [2**32, -(2**32), 2**31])
def test_distance_adapters_do_not_wrap_integer_state_codes(metric, bad):
    valid = np.array([[0, 0], [1, 1]], dtype=np.int64)
    invalid = valid.copy()
    invalid[1, 0] = bad
    for compute in (
        lambda: sequences_distance(invalid, metric=metric),
        lambda: sequences_distance_between(valid, invalid, metric=metric),
        lambda: sequences_distance_between(invalid, valid, metric=metric),
    ):
        with pytest.raises(ValueError, match="state codes"):
            compute()


def test_public_clara_does_not_cluster_wrapped_uint64_codes():
    X = np.array([[0, 0], [2**32, 0], [1, 1], [1, 0]], dtype=np.uint64)
    with pytest.raises(ValueError, match="state codes"):
        seqclararange(X, R=1, sample_size=4, kvals=[2], seqdist_args={"method": "HAM"})


def test_mixed_sequence_ids_preserve_clara_and_fuzzy_rows():
    from traminex import seqdef

    from weightedcluster.fuzzy import _prepare_fuzzyseqplot_data

    X = np.array([["A", "A"], ["A", "B"], ["B", "A"], ["B", "B"]])
    # Since traminex 5ecc8d89 (re-pinned 2026-11-23), IDs that collide as R's
    # as.character text, such as 1 and "1", are refused as R refuses duplicate
    # row.names, so this case can no longer be built. Mixed int/str IDs that do
    # not collide keep the purpose of the test: typed identities must survive.
    with pytest.raises(ValueError, match="duplicate 'row.names'"):
        seqdef(X, id=[1, "1", 2, "2"])
    mixed = seqdef(X, id=[1, "x", 2, "y"], weights=[1.0, 2.0, 3.0, 4.0])
    control = seqdef(X, id=["p1", "p2", "p3", "p4"], weights=[1.0, 2.0, 3.0, 4.0])
    outputs = [
        seqclararange(
            sequence,
            R=1,
            sample_size=4,
            kvals=[2],
            seqdist_args={"method": "HAM"},
            replay_samples=np.array([[0, 1, 2, 3]]),
            keep_diss=True,
        )
        for sequence in (mixed, control)
    ]
    np.testing.assert_array_equal(
        outputs[0]["clustering"]["cluster2"], outputs[1]["clustering"]["cluster2"]
    )
    ac = wcAggregateCases(mixed)
    np.testing.assert_array_equal(mixed.data[ac["aggIndex"]][ac["disaggIndex"]], mixed.data)
    prepared = _prepare_fuzzyseqplot_data(
        mixed, np.array([[1.0, 0.0], [0.8, 0.2], [0.2, 0.8], [0.0, 1.0]])
    )
    for position, identity in zip(prepared["source_indices"], prepared["source_ids"], strict=True):
        assert type(identity) is type(mixed.ids[position])
        assert identity == mixed.ids[position]


@pytest.mark.parametrize(
    "names",
    [
        ["é", "漢字", "é é", "_x", ".2x", "if", ""],
        ["a", "a", "a.1", "a", "a.2", "a.1"],
        ["a b", "a.b", "a.b.1", "à_b", "１２", "a²", ".٢"],
    ],
)
def test_property_names_match_live_r_locale_and_reserved_suffixes(r_parity_session, names):
    from rpy2.robjects import StrVector

    from weightedcluster.proptree import _r_make_names

    expected = list(r_parity_session.r["make.names"](StrVector(names), unique=True))
    assert _r_make_names(names) == expected


def test_unicode_spell_properties_match_live_r_without_phantom_columns(r_parity_session):
    import pandas as pd

    from weightedcluster import seqpropclust

    X = np.array([["é", "é", "漢字"], ["漢字", "é", "é"], ["é", "漢字", "é"]])
    expected = r_parity_session.seqpropclust_properties(X, ["spell.dur", "spell.age"])
    actual = seqpropclust(
        X, np.zeros((3, 3)), properties=["spell.dur", "spell.age"], prop_only=True
    )
    assert list(actual.columns) == expected["names"]
    for column in expected["names"]:
        values = [
            float(value) if value != "<NA>" else np.nan for value in expected["values"][column]
        ]
        np.testing.assert_allclose(
            pd.to_numeric(actual[column]).to_numpy(dtype=float, na_value=np.nan),
            values,
            rtol=0,
            atol=0,
            equal_nan=True,
        )
