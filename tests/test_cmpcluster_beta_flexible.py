import numpy as np

from weightedcluster import wcCmpCluster


def test_cmpcluster_beta_flexible_basic():
    # Small distance matrix (5 points)
    D = np.array(
        [
            [0.0, 0.2, 1.0, 1.1, 1.2],
            [0.2, 0.0, 1.0, 1.1, 1.2],
            [1.0, 1.0, 0.0, 0.2, 0.3],
            [1.1, 1.1, 0.2, 0.0, 0.2],
            [1.2, 1.2, 0.3, 0.2, 0.0],
        ]
    )
    out = wcCmpCluster(D, maxcluster=4, method=["beta.flexible"])  # custom linkage
    assert "beta.flexible" in out
    kvals = out["beta.flexible"]["kvals"]
    assert kvals == [2, 3, 4]
    clust = out["beta.flexible"]["clustering"]
    for k in kvals:
        lab = np.asarray(clust[f"cluster{k}"])
        assert lab.shape[0] == D.shape[0]
        assert set(np.unique(lab)).issubset(set(range(1, k + 1)))


def test_cmpcluster_beta_flexible_values_match_live_r_on_tied_distances(r_parity_session):
    """GAP-2 of the 2026-11-22 integrated audit: values, not shapes, on ties.

    The fixture holds three pairs at 0.2 and two at 1.0, so the merge order
    depends on cluster::agnes's tie rule (finding M8).
    """
    from .r_parity_utils import canonical_partition

    D = np.array(
        [
            [0.0, 0.2, 1.0, 1.1, 1.2],
            [0.2, 0.0, 1.0, 1.1, 1.2],
            [1.0, 1.0, 0.0, 0.2, 0.3],
            [1.1, 1.1, 0.2, 0.0, 0.2],
            [1.2, 1.2, 0.3, 0.2, 0.0],
        ]
    )
    out = wcCmpCluster(D, maxcluster=4, method=["beta.flexible"], pam_combine=False)
    expected = r_parity_session.wc_cmp_cluster(
        D, maxcluster=4, method="beta.flexible", pam_combine=False
    )
    for k in (2, 3, 4):
        observed = np.asarray(out["beta.flexible"]["clustering"][f"cluster{k}"], dtype=int)
        reference = np.asarray(expected["clustering"][f"cluster{k}"], dtype=int)
        assert canonical_partition(observed) == canonical_partition(reference)
    names = expected["stats_names"]
    for stat in ("ASW", "PBC", "HC", "CH"):
        np.testing.assert_allclose(
            np.asarray(out["beta.flexible"]["stats"][stat], dtype=float),
            np.asarray(expected["stats_matrix"], dtype=float)[:, names.index(stat)],
            rtol=0.0,
            atol=1e-10,
        )
