import numpy as np
import pytest

from weightedcluster import seqclararange, wcClusterQuality, wcKMedoids
from weightedcluster._seqdist import sequences_distance


def _labels1b_to_0(labels1b: np.ndarray) -> np.ndarray:
    uniq = np.unique(labels1b)
    mapping = {int(u): i for i, u in enumerate(uniq.tolist())}
    return np.array([mapping[int(v)] for v in labels1b], dtype=int)


def test_om_distance_and_core_quality_match_python():
    _core = pytest.importorskip("weightedcluster._wc_core")
    # Two obvious clusters in sequence space
    X = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1],
            [0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 0],
            [1, 1, 1, 0, 1],
            [1, 1, 0, 1, 1],
        ]
    )
    # OM distances with indel=1.0, default substitution costs
    D = sequences_distance(X, metric="OM", normalize=True, indel=1.0)
    assert D.shape == (8, 8)
    # Cluster
    res = wcKMedoids(D, 2)
    labels1b = res["clustering"]
    labels0 = _labels1b_to_0(labels1b)

    # Core fast-path cluster quality
    stats_core, asw_core, asw_w_core = _core.cluster_quality(D, labels0)
    # Python wrapper
    q = wcClusterQuality(D, labels1b)
    stats_py = q["stats"]
    # Compare a few main metrics (tolerant)
    for key in ["ASW", "R2", "CH"]:
        v_core = float(stats_core[key])
        v_py = float(stats_py[key])
        assert np.isfinite(v_core) and np.isfinite(v_py)
        assert abs(v_core - v_py) <= 1e-6


def test_seqclararange_with_om_smoke():
    X = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 0],
        ]
    )
    out = seqclararange(
        X,
        R=2,
        sample_size=3,
        kvals=[2],
        # Explicit costs: R's seqdist requires sm for OM, and the former implicit
        # cost of 2 is now refused as R refuses it (2026-11-22 fix cycle, NEW-25).
        seqdist_args={"method": "OM", "indel": 1.0, "sm": 2.0},
        # Fixed draws with at least two distinct cases: R stops when a draw has
        # fewer distinct cases than k (2026-11-22 integrated audit, M10), and an
        # unseeded draw of 3 from 4 cases did so about one run in eight.
        replay_samples=np.array([[0, 1, 2], [1, 2, 3]]),
    )
    assert out["kvals"] == [2]
    assert "clustering" in out and "stats" in out and "clara" in out
