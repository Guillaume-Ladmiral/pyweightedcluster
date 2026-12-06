"""Regressions for the 2026-11-22 integrated audit, slice E (medoids, hierarchy, naming).

M8  -- flexible-beta linkage breaks exact ties as ``cluster::agnes`` does.
M9  -- seqclustname merges groups that share a medoid label, as R's factor does.
L6  -- every hierarchical method refuses negative or non-finite dissimilarities alike.
L11 -- DIANA refuses maxcluster=2 like the other hierarchies and R.
L13 -- zero total mass in average/centroid linkage gives R's message.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from traminex import seqdef

import weightedcluster as wc

from .r_parity_utils import canonical_partition


def _r_partitions(session, D: np.ndarray, maxcluster: int, method: str) -> dict[int, tuple]:
    r = session.wc_cmp_cluster(D, maxcluster=maxcluster, method=method, pam_combine=False)
    kvals = np.asarray(r["kvals"], dtype=int).reshape(-1)
    return {
        int(k): canonical_partition(np.asarray(r["clustering"][f"cluster{int(k)}"], dtype=int))
        for k in kvals
    }


def _py_partitions(D: np.ndarray, maxcluster: int, method: str) -> dict[int, tuple]:
    out = wc.wcCmpCluster(D, maxcluster=maxcluster, method=[method], pam_combine=False)[method]
    return {
        int(k): canonical_partition(np.asarray(out["clustering"][f"cluster{int(k)}"], dtype=int))
        for k in out["kvals"]
    }


def _tie_fixtures():
    yield "five-equidistant", np.ones((5, 5)) - np.eye(5)
    rng = np.random.default_rng(20261123)
    for index in range(4):
        n = 7
        upper = rng.integers(1, 4, size=(n, n)).astype(float)
        D = np.triu(upper, 1)
        yield f"integer-{index}", D + D.T


@pytest.mark.parametrize("name, D", list(_tie_fixtures()), ids=[n for n, _ in _tie_fixtures()])
def test_m8_flexible_beta_breaks_ties_like_cluster_agnes(r_parity_session, name, D):
    maxcluster = min(5, D.shape[0] - 1)
    expected = _r_partitions(r_parity_session, D, maxcluster, "beta.flexible")
    observed = _py_partitions(D, maxcluster, "beta.flexible")
    assert observed == expected


def test_m8_five_equidistant_points_match_the_reported_r_cut():
    D = np.ones((5, 5)) - np.eye(5)
    out = wc.wcCmpCluster(D, maxcluster=4, method=["beta.flexible"], pam_combine=False)
    labels = np.asarray(out["beta.flexible"]["clustering"]["cluster4"])
    # R: [1, 2, 3, 4, 4] (agnes merges the last tied pair, observations 4 and 5).
    assert canonical_partition(labels) == canonical_partition(np.array([1, 2, 3, 4, 4]))


def test_m9_groups_sharing_a_medoid_label_merge_like_r(r_parity_session):
    rows = [["a", "b"], ["a", "b"], ["a", "c"], ["a", "b"], ["a", "b"], ["b", "c"]]
    sts = seqdef(np.array(rows, dtype=object), alphabet=["a", "b", "c"])
    group = np.array([1, 1, 1, 2, 2, 2])
    X = np.asarray(sts.data)
    D = (X[:, None, :] != X[None, :, :]).sum(-1).astype(float)
    observed = wc.seqclustname(sts, group, D)
    expected_levels = list(
        r_parity_session.r(
            "local({ s <- suppressMessages(seqdef(rbind(c('a','b'),c('a','b'),c('a','c'),"
            "c('a','b'),c('a','b'),c('b','c')), alphabet=c('a','b','c'))); "
            "levels(suppressMessages(seqclustname(s, c(1,1,1,2,2,2), "
            "suppressMessages(seqdist(s, method='HAM'))))) })"
        )
    )
    assert list(observed.categories) == expected_levels
    assert len(observed.categories) == 1
    assert list(np.asarray(observed.codes)) == [0] * 6


@pytest.mark.parametrize(
    "method",
    ["single", "complete", "average", "ward.D2", "ward.D", "centroid", "median", "beta.flexible"],
)
@pytest.mark.parametrize("bad", ["negative", "infinite"])
def test_l6_every_hierarchy_refuses_invalid_dissimilarities_alike(method, bad):
    x = np.array([0.0, 1.0, 3.0, 7.0, 8.0])
    D = np.abs(x[:, None] - x[None, :])
    if bad == "negative":
        D[0, 1] = D[1, 0] = -1.0
    else:
        D[0, 4] = D[4, 0] = np.inf
    with pytest.raises(ValueError, match="finite and non-negative dissimilarities"):
        wc.wcCmpCluster(D, maxcluster=3, method=[method], pam_combine=False)


def test_l11_diana_refuses_maxcluster_two_like_r():
    x = np.array([0.0, 1.0, 3.0, 7.0, 8.0])
    D = np.abs(x[:, None] - x[None, :])
    for method in ("diana", "average", "beta.flexible"):
        with pytest.raises(ValueError, match="ncluster should be greater than 2"):
            wc.wcCmpCluster(D, maxcluster=2, method=[method], pam_combine=False)
    # Control: PAM accepts maxcluster=2, as in R.
    out = wc.wcCmpCluster(D, maxcluster=2, method=["pam"], pam_combine=False)
    assert out["pam"]["kvals"] == [2]


@pytest.mark.parametrize("method", ["average", "centroid"])
@pytest.mark.parametrize("weights", [[0.0, 0.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, 1.0, 1.0]])
def test_l13_zero_total_mass_gives_rs_message(method, weights):
    x = np.array([0.0, 1.0, 3.0, 7.0, 8.0])
    D = np.abs(x[:, None] - x[None, :])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="NaN dissimilarity value in intermediate results"):
            wc.wcCmpCluster(
                D, maxcluster=3, method=[method], weights=np.asarray(weights), pam_combine=False
            )


def test_l8_embed_then_ward_warns_that_weights_do_not_shape_the_hierarchy():
    x = np.array([0.0, 1.0, 3.0, 7.0, 8.0, 12.0])
    D = np.abs(x[:, None] - x[None, :])
    with pytest.warns(UserWarning, match="weights do not shape the hierarchy"):
        wc.wcCmpCluster(
            D,
            maxcluster=3,
            method=["ward.D2"],
            weights=np.array([1, 2, 1, 1, 3, 1.0]),
            embed_then_ward=True,
            pam_combine=False,
        )
    # Control: uniform weights give no warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wc.wcCmpCluster(
            D,
            maxcluster=3,
            method=["ward.D2"],
            weights=np.full(6, 2.0),
            embed_then_ward=True,
            pam_combine=False,
        )


@pytest.mark.parametrize(
    "frame, r_frame",
    [
        (pd.DataFrame({"a": range(1, 11), "b": 1}), "data.frame(a=1:10, b=1)"),
        (pd.DataFrame({"s": ["b", "a", "B", "A", "b"]}), "data.frame(s=c('b','a','B','A','b'))"),
        (
            pd.DataFrame({"x": [3, 12, 3, 1, 12, 20], "y": ["u", "v", "u", "U", "v", "w"]}),
            "data.frame(x=c(3,12,3,1,12,20), y=c('u','v','u','U','v','w'))",
        ),
    ],
    ids=["ten-numeric", "mixed-case-strings", "mixed-columns"],
)
def test_l10_aggregation_order_follows_r_under_c_utf8(r_parity_session, frame, r_frame):
    collation = str(r_parity_session.r("Sys.getlocale('LC_COLLATE')")[0])
    assert collation == "C.UTF-8"  # the project's mandated comparison locale
    expected = (
        np.asarray(r_parity_session.r(f"wcAggregateCases({r_frame})$aggIndex"), dtype=int) - 1
    )
    observed = np.asarray(wc.wcAggregateCases(frame)["aggIndex"], dtype=int)
    np.testing.assert_array_equal(observed, expected)


def _r_lines(session, expression: str) -> list[str]:
    return [str(line) for line in session.r(f"capture.output({expression})")]


def test_l12_print_clustrange_matches_r_lines_with_ties_and_nonfinite(r_parity_session):
    stats = {"PBC": [0.71234567, 0.5], "CH": [10.425, 1.5], "HC": [np.inf, np.nan]}
    table = wc.schemas.ClusteringTable(stats, column_names=list(stats))
    table.row_names = ["cluster2", "cluster3"]
    rendered = wc.print_clustrange({"stats": table}, digits=2).splitlines()
    expected = _r_lines(
        r_parity_session,
        "print(round(data.frame(PBC=c(0.71234567, 0.5), CH=c(10.425, 1.5), HC=c(Inf, NaN), "
        "row.names=c('cluster2','cluster3')), 2))",
    )
    assert rendered == expected


def test_l12_print_clustrangefamily_matches_r_lines(r_parity_session):
    x = np.array([0.0, 1.0, 3.0, 7.0, 8.0, 12.0, 13.0, 20.0])
    D = np.abs(x[:, None] - x[None, :])
    family = wc.wcCmpCluster(D, maxcluster=3, method=["single", "complete"])
    rendered = wc.print_clustrangefamily(family, max_rank=2).splitlines()
    expected = _r_lines(
        r_parity_session,
        "print(suppressMessages(wcCmpCluster(as.matrix(dist(c(0,1,3,7,8,12,13,20))), "
        "maxcluster=3, method=c('single','complete'))), max.rank=2)",
    )
    assert rendered == expected


def test_l12_print_kmedoids_spells_infinity_like_r():
    x = np.array([0.0, 0.0, 5.0, 5.0])
    D = np.abs(x[:, None] - x[None, :])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = wc.wcKMedoids(D, 2)
    text = wc.print_kmedoids(result)
    assert "inf" not in text
    assert "Inf" in text


@pytest.mark.parametrize("method", ["ward.D", "ward.D2"])
def test_new3_zero_total_mass_in_ward_gives_rs_message(r_parity_session, method):
    """NEW-3 (same root cause as L13): three zero-mass clusters in a Ward update."""
    x = np.array([0.0, 1.0, 3.0, 7.0, 8.0])
    D = np.abs(x[:, None] - x[None, :])
    weights = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
    r_parity_session.r.assign(
        "n3w", __import__("rpy2.robjects", fromlist=["FloatVector"]).FloatVector(weights)
    )
    message = str(
        r_parity_session.r(
            "tryCatch({fastcluster::hclust(dist(c(0, 1, 3, 7, 8)), method='"
            + method
            + "', members=n3w); 'no error'}, error=function(e) conditionMessage(e))"
        )[0]
    )
    assert message == "NaN dissimilarity value in intermediate results."
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="^NaN dissimilarity value in intermediate results"):
            wc.wcCmpCluster(D, maxcluster=3, method=[method], weights=weights, pam_combine=False)
