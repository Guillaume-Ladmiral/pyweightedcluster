"""Prove the installed consumer tier with real public medoid, quality and null-model calls."""

from __future__ import annotations

import argparse
import importlib.util
import sys

import numpy as np

import weightedcluster as wc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tier", choices=("compiled", "numba", "pure"))
    tier = parser.parse_args().tier
    compiled = tier == "compiled"
    assert (importlib.util.find_spec("weightedcluster._wc_core") is not None) == compiled
    if sys.version_info[:2] == (3, 11) and tier == "pure":
        assert importlib.util.find_spec("numba") is None
    calls = set()

    def trace(frame, event, function):
        if event == "call":
            calls.add((frame.f_globals.get("__name__"), frame.f_code.co_name))
        elif event == "c_call":
            calls.add((getattr(function, "__module__", None), function.__name__))

    d = np.abs(np.subtract.outer([0.0, 1.0, 7.0, 9.0], [0.0, 1.0, 7.0, 9.0]))
    sys.setprofile(trace)
    try:
        fit = wc.wcKMedoids(d, 2, initialclust=[1, 3], npass=0)
        quality = wc.wcClusterQuality(d, fit["clustering"])
        states = np.array([[1, 1], [1, 2], [2, 2], [2, 1]])
        null = wc.seqnull(states, model="stateindep", random_state=41)
    finally:
        sys.setprofile(None)
    assert np.isfinite(quality["stats"]["PBC"])
    np.testing.assert_array_equal(fit["clustering"], [1, 1, 3, 3])
    assert null.shape == states.shape and np.isin(null, states).all()
    medoids = ("_wc_core" if compiled else "_fallback", "weighted_medoids")
    quality_route = {
        "compiled": ("_wc_core", "cluster_quality"),
        "numba": ("_numba", "cluster_quality_numba"),
        "pure": ("_fallback", "cluster_quality_r_permissive"),
    }[tier]
    null_route = (
        ("seqnull", "_seqnull_pos")
        if tier == "pure"
        else ("_numba", "seqnull_random_from_probs_numba")
    )
    for module, function in (medoids, quality_route, null_route):
        assert (f"weightedcluster.{module}", function) in calls, (tier, module, function)
    print(tier, medoids, quality_route, null_route, wc.get_backend_info()["numba"])


if __name__ == "__main__":
    main()
