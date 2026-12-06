"""Regressions for the 2026-11-22 integrated audit, slice H (bootstrap, null models, plots).

M14 -- overlapping serial ``bootclustrange`` calls keep their own worker context.
M15 -- string and fractional cluster labels work and equal an integer recoding.
M16 -- ``compute_baseline=False`` skips the full-data N x N distance matrix.
M17 -- replicate draws continue until every cluster is present, as R; impossible
       designs are refused up front.
M18 -- ``plot_seqnullcqi`` defaults to normalized values, as R.
M19 -- every advertised ``seqnullcqi`` statistic has a null distribution.
M20 -- ``seqnullcqi(parallel=True)`` survives Numba's workqueue threading layer.
L26 -- ``print_seqnullcqi(digits=0)`` prints as R's ``as.character(round(x, 0))``.
L27 -- the ARI box plot works on the installed matplotlib.
L28 -- ``seqnullcqi`` accepts a traminex ``STSList``.
L29 -- ``bootclustrange`` validates ``sampling`` and reports the sampling used.
L30 -- ``weighted=False`` is refused where the null model ignores it.
L31 -- pending tasks are cancelled after the first task error.
L32 -- legend numbers are formatted as R formats them.
L33 -- printed bootstrap tables round decimal ties as R 4.x.
L34 -- ``plot_bootclustrange(stat="ASW")`` accepts one statistic as a string.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
import time

import numpy as np
import pandas as pd
import pytest
import rpy2.robjects as ro

import weightedcluster as wc
import weightedcluster.boot as boot_module
from weightedcluster.plot import (
    _r_round_string,
    _seqnullcqi_plot_data,
    clustrange_plot_data,
    print_bootclustrange,
)

SEQ6 = np.array([[1, 1, 1], [1, 1, 2], [1, 2, 2], [2, 2, 2], [2, 2, 1], [2, 1, 1]])
REPLAY6 = [[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]]


def _boot(obj, seq, **extra):
    kw = dict(
        seqdist_args={"method": "HAM"},
        R=2,
        sample_size=6,
        sampling="random",
        parallel=False,
        replay_samples=REPLAY6,
    )
    kw.update(extra)
    return wc.bootclustrange(obj, seq, **kw)


# --------------------------------------------------------------------------- M14


def test_m14_overlapping_serial_calls_keep_their_own_context(monkeypatch):
    seq_a = SEQ6
    seq_b = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2]])
    obj = {"kvals": [2], "clustering": {"cluster2": np.array([1, 1, 1, 2, 2, 2])}}
    reference_a = np.asarray(_boot(obj, seq_a)["boot"][2]["ASW"], dtype=float)
    reference_b = np.asarray(_boot(obj, seq_b)["boot"][2]["ASW"], dtype=float)
    assert not np.allclose(reference_a, reference_b)

    original = boot_module.as_clustrange
    barrier = threading.Barrier(2, timeout=30)
    seen: set[int] = set()

    def synchronised(*args, **kwargs):
        ident = threading.get_ident()
        if ident not in seen:
            seen.add(ident)
            barrier.wait()  # both calls are inside their replicate loops
        return original(*args, **kwargs)

    monkeypatch.setattr(boot_module, "as_clustrange", synchronised)
    out: dict[str, object] = {}

    def run(name, seq):
        try:
            out[name] = _boot(obj, seq)
        except Exception as error:  # noqa: BLE001 - recorded for the assertion
            out[name] = error

    threads = [threading.Thread(target=run, args=(n, s)) for n, s in (("A", seq_a), ("B", seq_b))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    for name, reference in (("A", reference_a), ("B", reference_b)):
        assert not isinstance(out[name], Exception), out[name]
        np.testing.assert_array_equal(np.asarray(out[name]["boot"][2]["ASW"]), reference)


# --------------------------------------------------------------------------- M15


@pytest.mark.parametrize(
    "labels",
    [list("aaabbb"), [0.1, 0.1, 0.1, 0.2, 0.2, 0.2], ["b", "b", "b", "a", "a", "a"]],
    ids=["strings", "fractions", "reversed-strings"],
)
def test_m15_label_identity_is_preserved(labels):
    integer = _boot({"kvals": [2], "clustering": {"cluster2": np.array([1, 1, 1, 2, 2, 2])}}, SEQ6)
    other = _boot({"kvals": [2], "clustering": {"cluster2": np.array(labels)}}, SEQ6)
    for stat in ("ASW", "PBC", "HC", "CH"):
        np.testing.assert_array_equal(
            np.asarray(other["boot"][2][stat]), np.asarray(integer["boot"][2][stat])
        )
    assert list(other["clustering"]["cluster2"]) == list(labels)


def test_m15_string_labels_match_live_r(r_parity_session):
    obj = {"kvals": [2], "clustering": {"cluster2": np.array(list("aaabbb"))}}
    out = _boot(obj, SEQ6, R=1, replay_samples=[REPLAY6[0]])
    r_parity_session._assign_matrix("bX", SEQ6.astype(float))
    r_asw = float(
        np.array(
            r_parity_session.r(
                "local({ s <- suppressMessages(TraMineR::seqdef(bX)); "
                "d <- suppressMessages(TraMineR::seqdist(s, method='HAM')); "
                "WeightedCluster::as.clustrange(c('a','a','a','b','b','b'), diss=d)$stats[1, 'ASW'] })"
            ),
            copy=True,
        )[0]
    )
    assert float(np.asarray(out["boot"][2]["ASW"])[0]) == pytest.approx(r_asw, abs=1e-12)


# --------------------------------------------------------------------------- M16


def test_m16_compute_baseline_false_skips_the_full_distance_matrix(monkeypatch):
    rng = np.random.default_rng(3)
    X = rng.integers(1, 4, size=(60, 5))
    labels = np.repeat([1, 2, 3], 20)
    shapes: list[tuple[int, ...]] = []
    original = boot_module._boot_distance_matrix

    def recording(seqdata, **kwargs):
        shapes.append(np.asarray(seqdata).shape)
        return original(seqdata, **kwargs)

    monkeypatch.setattr(boot_module, "_boot_distance_matrix", recording)
    obj = {"kvals": [3], "clustering": {"cluster3": labels}}
    kw = dict(
        seqdist_args={"method": "HAM"}, R=3, sample_size=15, sampling="random", random_state=1
    )
    with_baseline = wc.bootclustrange(obj, X, **kw)
    assert (60, 5) in shapes
    shapes.clear()
    skipped = wc.bootclustrange(obj, X, compute_baseline=False, **kw)
    assert shapes and all(shape[0] == 15 for shape in shapes)
    assert skipped.additions["baseline_stats"] is None
    np.testing.assert_array_equal(
        np.asarray(skipped["boot"][3]["ASW"]), np.asarray(with_baseline["boot"][3]["ASW"])
    )


# --------------------------------------------------------------------------- M17


def _rare_design():
    rng = np.random.default_rng(0)
    X = rng.integers(1, 4, size=(200, 5))
    labels = np.r_[np.full(3, 3), np.repeat([1, 2], [98, 99])]
    return X, {"kvals": [3], "clustering": {"cluster3": labels}}


@pytest.mark.parametrize("seed", range(5))
def test_m17_rare_cluster_design_keeps_drawing_like_r(seed):
    X, obj = _rare_design()
    out = wc.bootclustrange(
        obj,
        X,
        seqdist_args={"method": "HAM"},
        R=30,
        sample_size=20,
        sampling="random",
        random_state=seed,
    )
    assert len(out["boot"][3]["ASW"]) == 30
    labels = obj["clustering"]["cluster3"]
    for sample in out.additions["samples"]:
        assert set(labels[sample]) == {1, 2, 3}


def test_m17_impossible_medoid_design_is_refused_up_front():
    X = np.random.default_rng(1).integers(1, 4, size=(30, 4))
    labels = np.repeat([1, 2, 3, 4], [9, 7, 7, 7])
    sc = wc.seqclararange(
        X, R=2, sample_size=20, kvals=[4], seqdist_args={"method": "HAM"}, random_state=2
    )
    medoids = np.asarray(sc["clara"][4]["medoids"], dtype=int)
    # Every medoid in cluster 1, so the random tail must cover clusters 2-4 alone.
    sc["clara"][4]["medoids"] = [0, 1, 2, 3][: medoids.size]
    sc["clustering"]["cluster4"] = labels
    with pytest.raises(ValueError, match="cannot contain every cluster"):
        wc.bootclustrange(
            sc, X, seqdist_args={"method": "HAM"}, R=2, sample_size=6, sampling="medoids"
        )


def test_m17_impossible_strata_design_is_refused_up_front():
    X = np.random.default_rng(1).integers(1, 4, size=(30, 4))
    labels = np.r_[[1, 1, 2, 2], np.full(26, 3)]
    # Stratum A (rows 0-3) alone holds clusters 1 and 2 but is allocated one
    # case of the four drawn, so no draw can contain both.
    strata = np.r_[np.zeros(4), np.ones(26)]
    with pytest.raises(ValueError, match="cannot contain every cluster"):
        wc.bootclustrange(
            {"kvals": [3], "clustering": {"cluster3": labels}},
            X,
            seqdist_args={"method": "HAM"},
            R=2,
            sample_size=4,
            sampling="strata",
            strata=strata,
        )


def test_m17_the_remaining_bound_is_reported(monkeypatch):
    import weightedcluster._boot_runtime as runtime

    monkeypatch.setattr(runtime, "MAX_DRAWS_PER_REPLICATE", 1)
    X, obj = _rare_design()
    with pytest.raises(RuntimeError, match="after 1 draw"):
        wc.bootclustrange(
            obj,
            X,
            seqdist_args={"method": "HAM"},
            R=30,
            sample_size=20,
            sampling="random",
            random_state=0,
        )


# --------------------------------------------------------------------------- M18 / M19


def _seqnull_case(session):
    from .test_r_parity_weightedcluster_2_0_phase2 import (
        _seqnullcqi_clustrange_from_contract,
        _seqnullcqi_costs,
        _seqnullcqi_replay_fixture,
    )

    X, clusters, nulls = _seqnullcqi_replay_fixture()
    costs = _seqnullcqi_costs()
    expected = session.seqnullcqi_complete_contract(
        X,
        clusters,
        nulls,
        seqdist_method="OM",
        seqdist_norm="none",
        seqdist_indel=0.83,
        seqdist_sm=costs,
        plot_stat="ASW",
        print_norm=True,
        print_quant=0.95,
        print_digits=2,
        seed=13,
    )
    actual = wc.seqnullcqi(
        X,
        _seqnullcqi_clustrange_from_contract(expected),
        R=4,
        seqdist_args={"method": "OM", "norm": "none", "sm": costs, "indel": 0.83},
        replay_null_sequences=nulls,
        random_state=13,
    )
    return actual, expected


def test_m18_plot_seqnullcqi_defaults_to_normalized_values_like_r(r_parity_session):
    import inspect

    actual, expected = _seqnull_case(r_parity_session)
    assert inspect.signature(wc.plot.plot_seqnullcqi).parameters["norm"].default is True
    density = _seqnullcqi_plot_data(actual, stat="ASW", type="density")
    np.testing.assert_allclose(
        density["max_t"], np.max(expected["semantic"]["null_normalized"], axis=1)
    )


def test_m19_every_advertised_statistic_has_a_null_distribution(r_parity_session):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    actual, _expected = _seqnull_case(r_parity_session)
    advertised = list(actual["clustrange"]["stats"])
    for stat in advertised:
        null = np.asarray(actual["stats"][stat], dtype=float)
        assert null.shape == (4, len(actual["clustrange"]["kvals"]))
        assert not np.all(np.isnan(null)), stat
    for stat in ("DB", "XB", "PBM", "Dunn"):
        assert stat in advertised
        figure = wc.plot.plot_seqnullcqi(actual, stat=stat)[0]
        plt.close(figure)
    printed = wc.plot.print_seqnullcqi(actual)
    assert list(printed.columns) == advertised


# --------------------------------------------------------------------------- M20


def test_m20_parallel_seqnullcqi_survives_the_workqueue_layer():
    pytest.importorskip("numba")
    script = textwrap.dedent("""
        import numpy as np
        from weightedcluster import seqnullcqi
        from weightedcluster.schemas import ClustrangeResult
        rng = np.random.default_rng(2)
        N, T = 60, 6
        X = rng.integers(0, 3, size=(N, T))
        lab = lambda k: np.minimum(np.arange(N) * k // N, k - 1) + 1
        cr = ClustrangeResult({"kvals": [2, 3], "clustering": {"cluster2": lab(2), "cluster3": lab(3)}})
        kw = dict(R=16, model="Markov", seqdist_args={"method": "HAM"}, random_state=11)
        s = seqnullcqi(X, cr, **kw)
        p = seqnullcqi(X, cr, parallel=True, n_jobs=4, **kw)
        same = all(np.array_equal(np.asarray(s["stats"][k]), np.asarray(p["stats"][k]), equal_nan=True) for k in s["stats"])
        print("EQUAL" if same and np.array_equal(s["seqdata"], p["seqdata"]) else "DIFFERENT")
        """)
    env = dict(os.environ, NUMBA_THREADING_LAYER="workqueue", PYTHONNOUSERSITE="1")
    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=600, env=env
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert completed.stdout.strip().endswith("EQUAL")


# --------------------------------------------------------------------------- L26 / L32 / L33


def _r_as_character_round(session, values, digits):
    ro.r.assign("rv", ro.FloatVector(values))
    return [str(v) for v in session.r(f"as.character(round(rv, {int(digits)}))")]


def test_l26_print_digits_zero_keeps_integer_zeros_like_r(r_parity_session):
    values = [10.0, 100.0, -20.0, 10.4, 0.0, 1e5, 2.5]
    expected = _r_as_character_round(r_parity_session, values, 0)
    assert [_r_round_string(v, 0) for v in values] == expected


def test_l32_legend_numbers_follow_r_formatting(r_parity_session):
    stats = {"ASW": [0.2, 0.31], "CH": [12345.678, 100000.0], "CHsq": [2.5, 1234567.89]}
    data = clustrange_plot_data(
        {"kvals": [2, 3], "stats": stats}, stat=["ASW", "CH", "CHsq"], norm="none"
    )
    expected = []
    for name, values in stats.items():
        low, high = _r_as_character_round(r_parity_session, [min(values), max(values)], 2)
        expected.append(f"{name} ( {low} / {high} )")
    assert expected == [
        "ASW ( 0.2 / 0.31 )",
        "CH ( 12345.68 / 1e+05 )",
        "CHsq ( 2.5 / 1234567.89 )",
    ]
    assert list(data["legend_labels"]) == expected


def test_l33_printed_bootstrap_tables_round_ties_like_r(r_parity_session):
    from weightedcluster.schemas import LabeledStatsTable

    obj = {
        "kvals": [2],
        "stats": LabeledStatsTable({"ASW": [10.425], "CH": [2.675]}, row_names=["cluster2"]),
    }
    printed = print_bootclustrange(obj, digits=2, bootstat="t0")
    expected = [float(v) for v in r_parity_session.r("round(c(10.425, 2.675), 2)")]
    assert [float(printed["ASW"].iloc[0]), float(printed["CH"].iloc[0])] == expected


# --------------------------------------------------------------------------- L27


def test_l27_ari_boxplot_works_on_the_installed_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import copy

    import matplotlib.pyplot as plt

    X = np.random.default_rng(5).integers(0, 3, size=(40, 5))
    out = wc.seqclararange(
        X,
        R=4,
        sample_size=20,
        kvals=[2, 3],
        seqdist_args={"method": "HAM"},
        stability=True,
        random_state=3,
    )
    forced = copy.deepcopy(out)
    for k in (2, 3):
        forced["clara"][k]["iteration"] = 1
    figure = wc.plot.plot_seqclararange_stability(forced, stat="ari.boxplot")[0]
    plt.close(figure)


# --------------------------------------------------------------------------- L28


def test_l28_seqnullcqi_accepts_a_sequence_object():
    from traminex import seqdef

    rng = np.random.default_rng(2)
    X = rng.integers(0, 3, size=(30, 5))
    labels = {"cluster2": np.repeat([1, 2], 15)}
    cr = wc.as_clustrange(labels, diss=(X[:, None, :] != X[None, :, :]).sum(-1).astype(float))
    kw = dict(R=3, model="stateindep", seqdist_args={"method": "HAM"}, random_state=4)
    from_array = wc.seqnullcqi(X, cr, **kw)
    from_object = wc.seqnullcqi(seqdef(X), cr, **kw)
    for stat in ("ASW", "PBC"):
        np.testing.assert_array_equal(
            np.asarray(from_object["stats"][stat]), np.asarray(from_array["stats"][stat])
        )
    with pytest.raises(TypeError, match="seqdef"):
        wc.seqnullcqi(np.array([["a", "b"], ["b", "a"]] * 5), cr, **kw)


# --------------------------------------------------------------------------- L29


def test_l29_sampling_is_validated_and_reported_honestly():
    obj = {"kvals": [2], "clustering": {"cluster2": np.array([1, 1, 1, 2, 2, 2])}}
    with pytest.raises(ValueError, match="sampling"):
        wc.bootclustrange(
            obj, SEQ6, seqdist_args={"method": "HAM"}, R=1, sample_size=6, sampling="clusterin"
        )
    medoid_request = wc.bootclustrange(
        obj,
        SEQ6,
        seqdist_args={"method": "HAM"},
        R=2,
        sample_size=4,
        sampling="medoids",
        random_state=3,
    )
    random_request = wc.bootclustrange(
        obj,
        SEQ6,
        seqdist_args={"method": "HAM"},
        R=2,
        sample_size=4,
        sampling="random",
        random_state=3,
    )
    # R draws at random when the object has no CLARA medoids.
    assert medoid_request.additions["sampling"] == "random"
    for left, right in zip(
        medoid_request.additions["samples"], random_request.additions["samples"], strict=True
    ):
        np.testing.assert_array_equal(left, right)


# --------------------------------------------------------------------------- L30


@pytest.mark.parametrize("model", ["stateindep", "Markov", "combined", "duration", "sequencing"])
def test_l30_weighted_false_is_refused_where_the_model_ignores_it(model):
    X = np.random.default_rng(1).integers(0, 3, size=(10, 4))
    with pytest.raises(ValueError, match="weighted is ignored"):
        wc.seqnull(X, model=model, weighted=False, random_state=1)


def test_l30_userpos_still_honours_weighted_false():
    X = np.random.default_rng(1).integers(0, 3, size=(10, 4))
    out = wc.seqnull(X, model="userpos", weighted=False, random_state=1)
    assert np.asarray(out).shape == X.shape


# --------------------------------------------------------------------------- L31


def test_l31_pending_tasks_are_cancelled_after_the_first_error():
    from weightedcluster._parallel import run_task_batch

    executed: list[int] = []
    lock = threading.Lock()

    def worker(index: int) -> int:
        if index == 0:
            raise RuntimeError("first task failed")
        time.sleep(0.2)
        with lock:
            executed.append(index)
        return index

    with pytest.raises(RuntimeError, match="first task failed"):
        run_task_batch(
            worker,
            list(range(40)),
            parallel=True,
            n_jobs=2,
            progressbar=False,
            desc="cancel",
            executor_kind="thread",
        )
    assert len(executed) <= 3


# --------------------------------------------------------------------------- L34


def test_l34_plot_bootclustrange_accepts_one_statistic_as_a_string():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    obj = {"kvals": [2], "clustering": {"cluster2": np.array([1, 1, 1, 2, 2, 2])}}
    out = _boot(obj, SEQ6)
    figure = wc.plot.plot_bootclustrange(out, stat="ASW")[0]
    plt.close(figure)


# --------------------------------------------------------------------------- NEW-2


def test_new2_infinite_bootstrap_statistic_has_silent_nan_stderr(r_parity_session):
    import warnings

    seq_b = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2]])
    obj = {"kvals": [2], "clustering": {"cluster2": np.array([1, 1, 1, 2, 2, 2])}}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = _boot(obj, seq_b)
    assert np.all(np.isinf(np.asarray(out["boot"][2]["CH"], dtype=float)))
    r_sd = float(np.array(r_parity_session.r("sd(c(Inf, Inf))"), copy=True)[0])
    assert np.isnan(r_sd)
    assert np.isnan(float(np.asarray(out["stderr"]["CH"])[0]))


# --------------------------------------------------------------------------- GAP-4


def test_gap4_stratified_draws_keep_the_exact_stratum_allocation():
    """GAP-4: fails if the stratified draw is replaced by a simple random draw.

    Strata of 50, 30 and 20 cases with samples of 20 are allocated exactly 10,
    6 and 4 cases (no rounding correction); every one of 30 replicates must
    hold exactly that many from each stratum. The mutation check is recorded in
    audit/whole-codebase-fix-2026-11-22/gap4-mutation.log.
    """
    rng = np.random.default_rng(12)
    X = rng.integers(1, 4, size=(100, 5))
    strata = np.repeat([0, 1, 2], [50, 30, 20])
    labels = np.tile([1, 2], 50)
    out = wc.bootclustrange(
        {"kvals": [2], "clustering": {"cluster2": labels}},
        X,
        seqdist_args={"method": "HAM"},
        R=30,
        sample_size=20,
        sampling="strata",
        strata=strata,
        random_state=3,
    )
    assert out.additions["sampling"] == "strata"
    for sample in out.additions["samples"]:
        counts = np.bincount(strata[np.asarray(sample)], minlength=3)
        np.testing.assert_array_equal(counts, [10, 6, 4])


def test_joint_bootstrap_design_refused_before_first_draw(monkeypatch):
    cols = {"a": [1, 2, 3, 3, 3], "b": [1, 1, 2, 3, 4]}
    kw = dict(R=1, sampling="random", compute_baseline=False, random_state=81)
    result = wc.bootclustrange(cols, SEQ6[:5], sample_size=5, **kw)
    assert result.additions["sampling"] == "random"
    monkeypatch.setattr(
        boot_module, "_draw_bootstrap_sample", lambda **kw: pytest.fail("draw attempted")
    )
    with pytest.raises(ValueError, match="jointly"):
        wc.bootclustrange(cols, SEQ6[:5], sample_size=4, **kw)

    from weightedcluster import _boot_controls as controls

    partitions = {"cluster3": np.array(cols["a"]), "cluster4": np.array(cols["b"])}
    design = dict(clustering=partitions, kvals=[3, 4], medoids=None, strata_idx=None)
    for mode, overrides in (
        ("strata", {"strata_idx": {"one": np.arange(5)}}),
        ("medoids", {"medoids": np.array([0])}),
    ):
        opts = design | overrides
        with pytest.raises(ValueError, match="jointly"):
            controls._refuse_impossible_design(sampling=mode, sample_size=4, **opts)
        controls._refuse_impossible_design(sampling=mode, sample_size=5, **opts)
    monkeypatch.setattr(controls, "combinations", lambda *_: pytest.fail("unbounded search"))
    for n in (32, 65):
        larger = {key: np.resize(partition, n) for key, partition in partitions.items()}
        controls._refuse_impossible_design(
            sampling="random", sample_size=n // 2, **(design | {"clustering": larger})
        )


@pytest.mark.parametrize("missing", [0, 2, 5, None])
@pytest.mark.parametrize("parallel", [False, True])
def test_missing_strata_fail_before_replay_or_workers(missing, parallel):
    strata = ["a", 1, 1, "b", "b", "b"]
    if missing is None:
        strata = [None] * 6
    else:
        strata[missing] = np.nan
    with pytest.raises(ValueError, match="strata must not contain missing"):
        _boot({"k": [1, 1, 1, 2, 2, 2]}, SEQ6, sampling="strata", strata=strata, parallel=parallel)


@pytest.mark.parametrize("baseline", [False, True])
def test_missing_cluster_labels_fail_before_baseline_or_sampling(monkeypatch, baseline):
    def unexpected_distance(*args, **kwargs):
        pytest.fail("invalid cluster labels reached distance calculation")

    monkeypatch.setattr(boot_module, "_boot_distance_matrix", unexpected_distance)
    for labels in (
        [1, 1, 1, 2, 2, np.nan],
        ["a", "a", "a", "b", "b", np.nan],
        [1, 1, 1, 2, 2, pd.NA],
        [1, 1, 1, 2, 2, None],
    ):
        for partition in ({"k": labels}, [[v] for v in labels], pd.DataFrame({"k": labels})):
            with pytest.raises(ValueError, match="clustering columns must not contain missing"):
                _boot(partition, SEQ6, sampling="clustering", compute_baseline=baseline)


def test_missing_explicit_stratum_fails_before_full_distance(monkeypatch):
    def unexpected_distance(*args, **kwargs):
        pytest.fail("invalid strata reached distance calculation")

    monkeypatch.setattr(boot_module, "_boot_distance_matrix", unexpected_distance)
    with pytest.raises(ValueError, match="strata must not contain missing"):
        _boot({"k": [1, 1, 1, 2, 2, 2]}, SEQ6, sampling="strata", strata=[1, 1, 1, 2, 2, pd.NA])


@pytest.mark.parametrize("baseline", [False, True])
@pytest.mark.parametrize("size", [4, 8])
def test_bootstrap_additions_and_retained_distances(baseline, size):
    rows = np.arange(24).reshape(12, 2) % 7
    result = wc.bootclustrange(
        {"k": np.arange(12) % 2},
        rows,
        R=3,
        sample_size=size,
        sampling="medoids",
        compute_baseline=baseline,
        random_state=7,
    )
    assert result.additions["sampling"] == "random"
    assert (result.additions["baseline_stats"] is not None) == baseline
    assert sum(m.nbytes for m in result.additions["distances"]) == 3 * 8 * size**2
