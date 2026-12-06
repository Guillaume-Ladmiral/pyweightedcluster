"""Regressions for the 2026-11-22 integrated audit, slice G (property trees).

M12 -- ``wcPropertyClustering`` uses R's ``disstree`` defaults (R = 1000, pval = 0.01).
M13 -- ``seqpropclust(weights=...)`` is honoured for an unweighted ``STSList`` and wins
       over attached weights, as in ``wcAggregateCases``.
L35 -- ``dtprune``/``maxcluster`` above the leaf count return the tree, as R does.
L36 -- ``as_seqtree`` gives NaN for a zero-weight node, as R does.
L37 -- property names use the sequence column labels and R's ``other.prop`` names.
L39 -- ``properties="state"`` is one property name.
L40 -- duplicated property names are refused with a clear message.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from traminex import seqdef

import weightedcluster as wc


def _r_pt_default_data(session):
    session.r(
        "set.seed(5); n <- 60; g <- rep(c(0, 1), each=30); y <- rnorm(n) + 3*g; "
        "ptd <- as.matrix(dist(y)); "
        "ptp <- data.frame(sig=g + rnorm(n, sd=0.2), noise1=rnorm(n), noise2=rnorm(n), "
        "noise3=sample(c('a', 'b', 'c'), n, TRUE))"
    )
    d = np.array(session.r("ptd"), dtype=float, copy=True).reshape(60, 60, order="F")
    props = pd.DataFrame(
        {
            "sig": np.array(session.r("ptp$sig"), dtype=float, copy=True),
            "noise1": np.array(session.r("ptp$noise1"), dtype=float, copy=True),
            "noise2": np.array(session.r("ptp$noise2"), dtype=float, copy=True),
            "noise3": pd.Categorical([str(v) for v in session.r("ptp$noise3")]),
        }
    )
    return d, props


def test_m12_property_clustering_uses_disstree_defaults_like_r(r_parity_session):
    """R's wrapper uses disstree's R = 1000 and pval = 0.01.

    On the audit's data the second split's p-value lies near 0.01 (0.007 to
    0.01 in R and Python), so R itself returns 2 or 3 leaves depending on the
    seed (3, 2, 3, 3, 2 for seeds 1-5; audit/whole-codebase-fix-2026-11-22/
    probe_m12_pvalues.log). One permutation gave 10 leaves. The root p-value is
    1/1000, the resolution of 1000 permutations, in both.
    """
    d, props = _r_pt_default_data(r_parity_session)
    r_out = np.array(
        r_parity_session.r(
            "local({ set.seed(1); st <- suppressMessages(WeightedCluster::wcPropertyClustering(ptd, ptp)); "
            "c(length(unique(st$fitted[, 1])), st$root$split$info$pval) })"
        ),
        dtype=float,
        copy=True,
    )
    assert int(r_out[0]) in {2, 3}
    assert r_out[1] == pytest.approx(1.0 / 1000.0)
    one_permutation = wc.wcPropertyClustering(d, props, R=1, random_state=1)
    assert len(np.unique(one_permutation["fitted"])) == 10
    for seed in (1, 2, 3):
        tree = wc.wcPropertyClustering(d, props, random_state=seed)
        assert len(np.unique(tree["fitted"])) in {2, 3}
        assert tree["root"]["split"]["info"]["pval"] == pytest.approx(1.0 / 1000.0)
        assert tree["info"]["R"] == 1000


def test_m12_seqpropclust_keeps_rs_default_of_one_permutation():
    import inspect

    assert inspect.signature(wc.seqpropclust).parameters["R"].default == 1


def _sp_case():
    rng = np.random.default_rng(8)
    X = rng.choice(["Emp", "Unemp", "Edu"], size=(30, 6))
    w = rng.uniform(0.3, 2.5, 30)
    D = (X[:, None, :] != X[None, :, :]).sum(-1).astype(float)
    return X, w, D


def test_m13_weights_keyword_is_honoured_for_an_unweighted_stslist():
    X, w, D = _sp_case()
    kw = dict(R=1, min_size=0.05, max_depth=3, properties=["state", "duration"])
    attached = wc.seqpropclust(seqdef(X, weights=w), D, **kw)
    keyword = wc.seqpropclust(seqdef(X), D, weights=w, **kw)
    assert keyword["root"]["info"]["n"] == pytest.approx(w.sum())
    assert keyword["root"]["info"]["n"] == attached["root"]["info"]["n"]
    np.testing.assert_array_equal(keyword["fitted"], attached["fitted"])


def test_m13_explicit_weights_win_over_attached_weights():
    X, w, D = _sp_case()
    kw = dict(R=1, min_size=0.05, max_depth=3, properties=["state"])
    ones = wc.seqpropclust(seqdef(X, weights=w), D, weights=np.ones(30), **kw)
    assert ones["root"]["info"]["n"] == pytest.approx(30.0)
    with pytest.raises(ValueError, match="weights"):
        wc.seqpropclust(seqdef(X), D, weights=np.ones(29), **kw)


def _tree_case():
    rng = np.random.default_rng(3)
    n = 40
    g = np.repeat([0.0, 1.0], n // 2)
    y = rng.normal(size=n) + 3 * g
    d = np.abs(y[:, None] - y[None, :])
    props = pd.DataFrame({"sig": g + rng.normal(scale=0.2, size=n), "noise": rng.normal(size=n)})
    return d, props


def test_l35_dtprune_above_the_leaf_count_returns_the_tree_like_r():
    d, props = _tree_case()
    tree = wc.wcPropertyClustering(d, props, R=1)
    leaves = len(np.unique(tree["fitted"]))
    pruned = wc.dtprune(tree, leaves + 50)
    np.testing.assert_array_equal(pruned["fitted"], tree["fitted"])
    assert pruned["info"]["prune"] == leaves + 50
    capped = wc.wcPropertyClustering(d, props, R=1, maxcluster=leaves + 50)
    np.testing.assert_array_equal(capped["fitted"], tree["fitted"])


def test_l36_as_seqtree_zero_weight_node_gives_nan_like_r(r_parity_session):
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    rng = np.random.default_rng(4)
    n = 24
    pts = np.r_[rng.normal(0, 1, (12, 2)), rng.normal(6, 1, (12, 2))]
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    Z = linkage(squareform(d, checks=False), "average")
    labels = fcluster(Z, 2, "maxclust")
    w = rng.uniform(0.5, 2.0, n)
    w[labels == labels[0]] = 0.0
    X = rng.choice(["a", "b"], size=(n, 4))
    tree = wc.as_seqtree(Z, seqdef(X, weights=w), d, ncluster=4)
    assert len(np.unique(tree["fitted"])) == 4
    r_parity_session._assign_matrix("zd", d)
    import rpy2.robjects as ro

    ro.r.assign("zw", ro.FloatVector(w))
    r_parity_session._assign_matrix("zX", (X == "b").astype(float) + 1.0)
    r_stat = np.array(
        r_parity_session.r(
            "local({ hc <- hclust(as.dist(zd), 'average'); "
            "s <- suppressMessages(TraMineR::seqdef(zX, weights=zw)); "
            "r <- suppressMessages(WeightedCluster::as.seqtree(hc, seqdata=s, diss=zd, weighted=TRUE, ncluster=4)); "
            "c(length(unique(r$fitted[, 1])), r$info$adjustment$stat[, 1]) })"
        ),
        dtype=float,
        copy=True,
    )
    assert int(r_stat[0]) == 4
    observed = tree["adjustment"].stat["t0"].to_numpy(dtype=float)
    np.testing.assert_allclose(observed, r_stat[1:], rtol=0.0, atol=1e-12, equal_nan=True)


def test_l37_state_property_names_use_the_column_labels_like_r(r_parity_session):
    frame = pd.DataFrame(
        {
            "Jan": ["a", "b", "a", "b", "a", "a"],
            "Feb": ["b", "b", "a", "a", "b", "a"],
            "Mar": ["a", "a", "b", "b", "a", "b"],
        }
    )
    expected = [
        str(v)
        for v in r_parity_session.r(
            "colnames(suppressMessages(WeightedCluster::seqpropclust(suppressMessages(TraMineR::seqdef("
            "data.frame(Jan=c('a','b','a','b','a','a'), Feb=c('b','b','a','a','b','a'), "
            "Mar=c('a','a','b','b','a','b')))), diss=NULL, properties=c('state', 'Complexity'), "
            "prop.only=TRUE)))"
        )
    ]
    Z = np.zeros((6, 6))
    labelled = seqdef(frame, cnames=list(frame.columns))
    observed = wc.seqpropclust(labelled, Z, properties=["state", "Complexity"], prop_only=True)
    assert list(observed.columns) == expected
    from_frame = wc.seqpropclust(frame, Z, properties=["state", "Complexity"], prop_only=True)
    assert list(from_frame.columns) == expected


def test_l37_unnamed_other_prop_columns_follow_r(r_parity_session):
    X, w, D = _sp_case()
    m = np.random.default_rng(1).normal(size=(30, 2))
    r_names = [str(v) for v in r_parity_session.r("colnames(as.data.frame(matrix(0, 3, 2)))")]
    assert r_names == ["V1", "V2"]
    both = wc.seqpropclust(seqdef(X), D, properties=["Complexity"], other_prop=m, prop_only=True)
    assert list(both.columns[:2]) == ["other.prop.V1", "other.prop.V2"]
    only = wc.seqpropclust(seqdef(X), D, properties=[], other_prop=m, prop_only=True)
    assert list(only.columns) == ["V1", "V2"]


def test_l39_a_single_property_string_is_one_name():
    X, w, D = _sp_case()
    one = wc.seqpropclust(seqdef(X), D, properties="state", prop_only=True)
    listed = wc.seqpropclust(seqdef(X), D, properties=["state"], prop_only=True)
    pd.testing.assert_frame_equal(one, listed)


def test_l40_duplicated_property_names_are_refused_clearly():
    d, props = _tree_case()
    duplicated = pd.DataFrame(np.c_[props["sig"], props["noise"]], columns=["x", "x"])
    with pytest.raises(ValueError, match="property names must be unique.*x"):
        wc.wcPropertyClustering(d, duplicated, R=1)
