from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from typing import Dict, Optional

import numpy as np
from traminex import seqdist as traminex_seqdist

from ._boot_controls import (
    _build_bootstrap_worker_context,
    _prepare_bootstrap_controls,
)
from ._boot_inputs import _prepare_bootstrap_inputs
from ._boot_result import _build_bootclustrange_result
from ._boot_runtime import (
    bootstrap_worker_fn as _runtime_bootstrap_worker_fn,
)
from ._boot_runtime import (
    bootstrap_worker_once as _runtime_bootstrap_worker_once,
)
from ._boot_runtime import (
    clear_bootstrap_worker_context as _runtime_clear_bootstrap_worker_context,
)
from ._boot_runtime import (
    draw_bootstrap_sample as _runtime_draw_bootstrap_sample,
)
from ._boot_runtime import (
    draw_stratified_sample as _runtime_draw_stratified_sample,
)
from ._boot_runtime import (
    init_bootstrap_worker_context as _runtime_init_bootstrap_worker_context,
)
from ._boot_runtime import (
    sample_has_all_clusters as _runtime_sample_has_all_clusters,
)
from ._parallel import run_task_batch, runs_in_parallel
from ._seqdist import _validate_observed_substitution_costs, normalize_seqdist_config
from ._utils import generate_random_seed
from .range import as_clustrange
from .schemas import BootClustrangeResult

_init_bootstrap_worker_context = _runtime_init_bootstrap_worker_context
_clear_bootstrap_worker_context = _runtime_clear_bootstrap_worker_context
_draw_stratified_sample = _runtime_draw_stratified_sample
_sample_has_all_clusters = _runtime_sample_has_all_clusters
_draw_bootstrap_sample = _runtime_draw_bootstrap_sample


def _boot_distance_matrix(
    seqdata: np.ndarray,
    *,
    seqdist_args: Mapping[str, object],
    void: int | None = None,
) -> np.ndarray:
    """Delegate one installed-style sequence-distance call to public traminex.

    ``void`` is the structural end-of-sequence code of a variable-length
    ``STSList``; traminex deletes it before the distance, as R's ``seqdist``
    does on the subsetted sequence object (2026-11-22 integrated audit, H1).
    """
    config = normalize_seqdist_config(
        dict(seqdist_args), default_method="LCS", allow_named_costs=True
    )
    method = str(config["method"])
    forwarded: dict[str, object] = {}
    if config["substitution_costs"] is not None:
        forwarded["subm"] = config["substitution_costs"]
    if method in {"OM", "OMSPELL"}:
        indel = np.asarray(config["indel"], dtype=float)
        forwarded["indel"] = float(indel) if indel.ndim == 0 else indel
    if method == "OMSPELL" and config["timecost"] is not None:
        forwarded["expcost"] = float(config["timecost"])
    if config["norm"] != "none":
        forwarded["norm"] = str(config["norm"])
    if void is not None:
        forwarded["void"] = int(void)
    if "subm" in forwarded and not isinstance(forwarded["subm"], (str, np.str_)):
        # A named cost method ("TRATE", "CONSTANT", ...) is resolved and checked
        # by traminex's R-facing seqdist itself.
        _validate_observed_substitution_costs(
            seqdata,
            forwarded["subm"],
            method=method,
        )
    return np.asarray(
        traminex_seqdist(seqdata, method=method, **forwarded),
        dtype=float,
    )


def _bootstrap_worker_fn(iter_idx: int) -> Dict[str, object]:
    """Perform one bootstrap iteration using the shared runtime helper."""
    return _runtime_bootstrap_worker_fn(
        iter_idx,
        generate_random_seed_fn=generate_random_seed,
        sequence_distance_fn=_boot_distance_matrix,
        as_clustrange_fn=as_clustrange,
        draw_bootstrap_sample_fn=_draw_bootstrap_sample,
        sample_has_all_clusters_fn=_sample_has_all_clusters,
    )


def _bootstrap_worker_with_context(iter_idx: int, context: Dict[str, object]) -> Dict[str, object]:
    """Perform one bootstrap iteration with this call's own context (serial path)."""
    return _runtime_bootstrap_worker_once(
        iter_idx,
        context,
        generate_random_seed_fn=generate_random_seed,
        sequence_distance_fn=_boot_distance_matrix,
        as_clustrange_fn=as_clustrange,
        draw_bootstrap_sample_fn=_draw_bootstrap_sample,
        sample_has_all_clusters_fn=_sample_has_all_clusters,
    )


def bootclustrange(
    object: object,
    seqdata: np.ndarray,
    *,
    seqdist_args: Optional[Dict] = None,
    R: int = 100,
    sample_size: int = 1000,
    progressbar: bool = False,
    sampling: str = "clustering",
    strata: Optional[Sequence[int]] = None,
    random_state: Optional[int] = None,
    parallel: bool = False,
    n_jobs: Optional[int] = None,
    replay_samples: Sequence[Sequence[int]] | np.ndarray | None = None,
    compute_baseline: bool = True,
) -> BootClustrangeResult:
    """Estimate cluster-quality sampling distributions like WeightedCluster 2.0.

    ``replay_samples`` is a zero-based deterministic seam. It replaces only
    the stochastic subsample draw; public traminex distance computation and
    the package's ``as_clustrange`` quality path still run for every replicate.

    In the WeightedCluster 2.0 contract, weights attached to a traminex
    ``STSList`` are preserved as result metadata but are not passed to the
    baseline or replicate cluster-quality calculations. Pass a clustering
    whose construction already reflects the desired weighting; this function
    deliberately mirrors R rather than silently applying attached weights.

    ``compute_baseline`` (Python only, default ``True``) adds
    ``result.additions["baseline_stats"]``, the cluster quality of the full data. It
    needs one N x N distance matrix and full-data quality, so its time and
    memory grow with the square of N, whereas R computes distances only for
    each replicate's subsample. Pass ``compute_baseline=False`` for large data:
    ``baseline_stats`` is then ``None`` and only replicate-size distances are
    computed. Both modes retain R float64 sample_size by sample_size distance matrices
    in result.additions["distances"]. Replicate statistics are the same either way.

    ``sampling`` is ``"clustering"`` (stratified by the last clustering, as R),
    ``"strata"`` (requires ``strata``), ``"medoids"`` or ``"random"``; any other
    value is refused. Where R draws at random (``"medoids"`` without CLARA
    medoids, or ``"clustering"`` with explicit ``strata``), ``result.additions["sampling"]``
    reports ``"random"``. As in R, each replicate draws until every cluster of
    every clustering is present. Strata must have complete labels. Checks include
    per-partition bounds and exact joint coverage for at most 64 rows and 4,096
    candidate subsets. Larger joint designs can exhaust the retry limit.
    A replicate that still fails after
    ``MAX_DRAWS_PER_REPLICATE`` (100,000) draws raises instead of looping forever.
    Overlapping calls, for example from several threads, keep separate state.
    """
    inputs = _prepare_bootstrap_inputs(
        object,
        seqdata,
        seqdist_args=seqdist_args,
        R=R,
        sample_size=sample_size,
    )
    if not isinstance(compute_baseline, (bool, np.bool_)):
        raise TypeError("compute_baseline must be a boolean")
    controls = _prepare_bootstrap_controls(
        inputs,
        sampling=sampling,
        strata=strata,
        replay_samples=replay_samples,
    )
    baseline_stats = None
    if compute_baseline:
        # Python-only full-data baseline: quadratic in N (2026-11-22 audit, M16).
        baseline_distance = _boot_distance_matrix(
            inputs.sequence_matrix,
            seqdist_args=inputs.seqdist_args,
            void=inputs.void_code,
        )
        baseline_stats = as_clustrange(
            dict(inputs.clustering),
            diss=baseline_distance,
        )["stats"]

    seed = generate_random_seed(random_state, 0)
    worker_context = _build_bootstrap_worker_context(inputs, controls, seed=seed)

    tasks = list(range(inputs.R))
    if runs_in_parallel(parallel, n_jobs, n_tasks=len(tasks)):
        # Spawned worker processes belong to this call alone; the initializer
        # sets the context inside them only.
        results = run_task_batch(
            _bootstrap_worker_fn,
            tasks,
            parallel=parallel,
            n_jobs=n_jobs,
            progressbar=progressbar,
            desc="Bootstrap",
            executor_kind="process",
            initializer=_init_bootstrap_worker_context,
            initargs=(worker_context,),
        )
    else:
        # The serial path binds this call's own context. It used to set and
        # then clear one module-global context in the caller's process, so
        # overlapping calls from two threads exchanged results or failed
        # (2026-11-22 integrated audit, M14).
        results = run_task_batch(
            partial(_bootstrap_worker_with_context, context=worker_context),
            tasks,
            parallel=parallel,
            n_jobs=n_jobs,
            progressbar=progressbar,
            desc="Bootstrap",
            executor_kind="process",
        )

    return _build_bootclustrange_result(
        inputs,
        controls,
        baseline_stats=baseline_stats,
        results=results,
    )
