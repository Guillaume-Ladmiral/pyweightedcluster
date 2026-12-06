from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

from ._boot_inputs import _BootInputs
from ._boot_runtime import sample_has_all_clusters as _sample_has_all_clusters


@dataclass(slots=True)
class _BootstrapControls:
    sampling: str
    strata_idx: dict[object, np.ndarray] | None
    expected_unique: dict[int, np.ndarray]
    replay_samples: np.ndarray | None


def _strata_indices(strata: np.ndarray) -> dict[object, np.ndarray]:
    keys = list(dict.fromkeys(np.asarray(strata, dtype=object).reshape(-1).tolist()))
    return {
        key: np.flatnonzero(np.asarray(strata, dtype=object).reshape(-1) == key) for key in keys
    }


def _strata_allocation(
    strata_idx: Mapping[object, np.ndarray],
    sample_size: int,
) -> tuple[np.ndarray, int]:
    counts = np.asarray([len(indices) for indices in strata_idx.values()], dtype=float)
    proportions = counts / float(np.sum(counts))
    rounded = np.rint(proportions * int(sample_size)).astype(int)
    return rounded, int(sample_size - int(np.sum(rounded)))


_SAMPLING_CHOICES = ("clustering", "strata", "medoids", "random")


def _strata_can_cover(
    labels: np.ndarray,
    stratum_codes: np.ndarray,
    sizes: Sequence[int],
    base: Sequence[int],
    correction: int,
) -> bool:
    """Whether some allocation R can draw admits one case of every cluster.

    R allocates ``base`` cases to the strata and then moves ``|correction|``
    distinct strata, chosen at random, by ``sign(correction)``. A draw can
    contain every cluster exactly when this flow saturates the clusters:
    source -> cluster (1) -> each stratum holding one of its members (1) ->
    sink (the stratum's base, less one when ``correction < 0``), plus one
    optional unit per stratum through a shared node whose capacity is the
    number of strata that get the extra case (``correction > 0``) or keep
    their full base (``correction < 0``). Only allocations R can draw without
    an error count. SciPy's compiled maximum flow replaces a recursive
    matching that took seconds for hundreds of clusters and overflowed the
    recursion limit near a thousand (independent review, R3-2), and the
    shared node replaces a bound that gave every stratum the extra case
    (R3-3).
    """
    cluster_codes, _ = pd.factorize(np.asarray(labels, dtype=object).reshape(-1))
    n_clusters = int(cluster_codes.max()) + 1 if cluster_codes.size else 0
    n_strata = len(base)
    if n_clusters == 0:
        return True
    pairs = np.unique(cluster_codes.astype(np.int64) * n_strata + stratum_codes)
    pair_clusters = pairs // n_strata
    pair_strata = pairs % n_strata
    sizes_array = np.asarray(sizes, dtype=np.int64)
    base_array = np.minimum(np.asarray(base, dtype=np.int64), sizes_array)
    if correction > 0:
        direct = base_array
        optional = base_array + 1 <= sizes_array
        shared = int(correction)
    elif correction < 0:
        direct = np.maximum(base_array - 1, 0)
        optional = base_array >= 1
        # Strata with no base case cannot lose one, so they keep it.
        shared = n_strata + int(correction) - int(np.sum(base_array == 0))
    else:
        direct = base_array
        optional = np.zeros(n_strata, dtype=bool)
        shared = 0
    if shared < 0:
        return True  # every allocation fails as R's does; nothing loops

    source = 0
    first_stratum = 1 + n_clusters
    shared_node = first_stratum + n_strata
    sink = shared_node + 1
    stratum_nodes = first_stratum + np.arange(n_strata)
    rows = [
        np.zeros(n_clusters, dtype=np.int64),
        1 + pair_clusters,
        stratum_nodes[direct > 0],
        stratum_nodes[optional],
    ]
    columns = [
        1 + np.arange(n_clusters),
        first_stratum + pair_strata,
        np.full(int(np.sum(direct > 0)), sink),
        np.full(int(np.sum(optional)), shared_node),
    ]
    capacities = [
        np.ones(n_clusters, dtype=np.int64),
        np.ones(pairs.size, dtype=np.int64),
        direct[direct > 0],
        np.ones(int(np.sum(optional)), dtype=np.int64),
    ]
    if shared > 0:
        rows.append(np.asarray([shared_node]))
        columns.append(np.asarray([sink]))
        capacities.append(np.asarray([shared], dtype=np.int64))
    graph = csr_matrix(
        (
            np.concatenate(capacities).astype(np.int32),
            (np.concatenate(rows), np.concatenate(columns)),
        ),
        shape=(sink + 1, sink + 1),
    )
    return int(maximum_flow(graph, source, sink).flow_value) == n_clusters


def _refuse_impossible_design(
    *,
    sampling: str,
    sample_size: int,
    strata_idx: Mapping[object, np.ndarray] | None,
    medoids: np.ndarray | None,
    clustering: Mapping[str, np.ndarray],
    kvals: Sequence[int],
) -> None:
    """Refuse designs no draw can satisfy, where R would draw forever (M17)."""
    stratum_codes = None
    if sampling == "strata" and strata_idx:
        n_obs = int(sum(len(indices) for indices in strata_idx.values()))
        stratum_codes = np.empty(n_obs, dtype=np.int64)
        for position, indices in enumerate(strata_idx.values()):
            stratum_codes[np.asarray(indices, dtype=int)] = position
        base, correction = _strata_allocation(strata_idx, sample_size)
        sizes = [len(indices) for indices in strata_idx.values()]
    for k in kvals:
        labels = np.asarray(clustering[f"cluster{int(k)}"])
        if sampling == "medoids" and medoids is not None:
            missing = set(np.unique(labels).tolist()) - set(np.unique(labels[medoids]).tolist())
            if len(missing) > sample_size - int(medoids.size):
                raise ValueError(
                    f"a medoid sample of size {sample_size} cannot contain every cluster of "
                    f"cluster{int(k)}: {len(missing)} clusters have no medoid and only "
                    f"{sample_size - int(medoids.size)} random cases are drawn"
                )
        elif stratum_codes is not None:
            if not _strata_can_cover(labels, stratum_codes, sizes, base, correction):
                raise ValueError(
                    f"a stratified sample of size {sample_size} cannot contain every cluster of "
                    f"cluster{int(k)}: the strata allocations leave some cluster unreachable"
                )

    # Different partitions can require incompatible sets of rows even when
    # each is reachable individually. Enumerate only bounded small designs.
    if len(kvals) < 2:
        return
    n = len(clustering[f"cluster{kvals[0]}"])
    fixed = medoids if sampling == "medoids" and medoids is not None else np.empty(0, int)
    tail_size = sample_size - len(fixed)
    if n > 64 or tail_size > n or comb(n, tail_size) > 4096:
        return
    partitions = [np.asarray(clustering[f"cluster{k}"]) for k in kvals]
    counts = [len(np.unique(partition)) for partition in partitions]
    for tail in combinations(range(n), tail_size):
        sample = np.concatenate((fixed, np.asarray(tail, dtype=int)))
        if stratum_codes is not None:
            allocation = np.bincount(stratum_codes[sample], minlength=len(base))
            if not _valid_allocation(allocation, base, correction):
                continue
        if all(
            len(np.unique(partition[sample])) == count
            for partition, count in zip(partitions, counts, strict=True)
        ):
            return
    raise ValueError(
        f"a {sampling} sample of size {sample_size} cannot contain every cluster jointly"
    )


def _valid_allocation(actual: np.ndarray, base: np.ndarray, correction: int) -> bool:
    delta = actual - base
    if correction == 0:
        return bool(np.all(delta == 0))
    direction = np.sign(correction)
    return bool(
        np.all(np.isin(delta, (0, direction)))
        and np.count_nonzero(delta == direction) == abs(correction)
    )


def _validate_replay_samples(
    replay_samples: Sequence[Sequence[int]] | np.ndarray,
    *,
    R: int,
    sample_size: int,
    n_obs: int,
    sampling: str,
    strata_idx: Mapping[object, np.ndarray] | None,
    medoids: np.ndarray | None,
    clustering: Mapping[str, np.ndarray],
    kvals: Sequence[int],
) -> np.ndarray:
    raw = np.asarray(replay_samples)
    if raw.ndim != 2 or raw.shape != (R, sample_size):
        raise ValueError(f"replay_samples must have shape ({R}, {sample_size})")
    replay = np.asarray(raw, dtype=int)
    if not np.array_equal(raw, replay):
        raise ValueError("replay_samples must contain integer indices")
    if np.any(replay < 0) or np.any(replay >= n_obs):
        raise ValueError("replay_samples contain out-of-bounds indices")

    medoid_route = sampling == "medoids" and medoids is not None
    for row in replay:
        if medoid_route:
            resolved_medoids = medoids
            if resolved_medoids is None:  # defensive narrowing for alternate callers
                raise RuntimeError("medoid replay route requires medoid indices")
            if row.size < resolved_medoids.size or not np.array_equal(
                row[: resolved_medoids.size], resolved_medoids
            ):
                raise ValueError("each medoid replay sample must begin with the medoids")
            tail = row[resolved_medoids.size :]
            if np.unique(tail).size != tail.size:
                raise ValueError("the random medoid-sample tail must not contain duplicates")
        elif np.unique(row).size != row.size:
            raise ValueError("replay_samples must not contain duplicate indices")

        if sampling == "strata" and strata_idx:
            base, correction = _strata_allocation(strata_idx, sample_size)
            actual = np.asarray(
                [np.count_nonzero(np.isin(row, indices)) for indices in strata_idx.values()],
                dtype=int,
            )
            if not _valid_allocation(actual, base, correction):
                raise ValueError("replay sample does not match stratified rounding allocation")

        if not _sample_has_all_clusters(
            row,
            clustering=dict(clustering),
            expected_unique={
                int(k): np.unique(np.asarray(clustering[f"cluster{int(k)}"])) for k in kvals
            },
            kvals=kvals,
        ):
            raise ValueError("replay sample must preserve every cluster count")
    return replay.copy()


def _prepare_bootstrap_controls(
    inputs: _BootInputs,
    *,
    sampling: str,
    strata: Sequence[int] | None,
    replay_samples: Sequence[Sequence[int]] | np.ndarray | None,
) -> _BootstrapControls:
    X = inputs.sequence_matrix
    kvals = inputs.kvals
    clustering = inputs.clustering
    medoids = inputs.medoids
    R_int = inputs.R
    sample_size_int = inputs.sample_size
    n_obs = int(X.shape[0])
    sampling_requested = str(sampling)
    if sampling_requested not in _SAMPLING_CHOICES:
        # R silently draws at random for any other value; a typo is refused
        # (2026-11-22 integrated audit, L29).
        raise ValueError(
            f"sampling must be one of {', '.join(_SAMPLING_CHOICES)}; got {sampling_requested!r}"
        )
    strata_array = None if strata is None else np.asarray(strata, dtype=object).reshape(-1).copy()
    if strata_array is not None and strata_array.size != n_obs:
        raise ValueError("strata must have the same length as seqdata")

    if strata_array is not None and pd.isna(strata_array).any():
        raise ValueError("strata must not contain missing labels")

    resolved_sampling = sampling_requested
    strata_idx: dict[object, np.ndarray] | None = None
    if strata_array is None and sampling_requested == "clustering":
        strata_array = np.asarray(clustering[f"cluster{kvals[-1]}"]).reshape(-1).copy()
        strata_idx = _strata_indices(strata_array)
        allocation, _correction = _strata_allocation(strata_idx, sample_size_int)
        if np.any(allocation < 2):
            minimum_proportion = min(len(indices) / float(n_obs) for indices in strata_idx.values())
            considered = 2.0 / minimum_proportion
            raise ValueError(
                "[!] sample size is to small for the stratified sampling of "
                f"clustering. Consider a minimum value of {considered:g}"
            )
        resolved_sampling = "strata"
    elif sampling_requested == "strata":
        if strata_array is None or strata_array.size == 0:
            raise ValueError("sampling='strata' requires non-empty strata")
        strata_idx = _strata_indices(strata_array)

    if resolved_sampling == "clustering" or (resolved_sampling == "medoids" and medoids is None):
        # R draws at random here (explicit strata with "clustering", or no CLARA
        # medoids); report what was done (2026-11-22 integrated audit, L29).
        resolved_sampling = "random"
    medoid_route = resolved_sampling == "medoids" and medoids is not None
    random_draw_size = (
        sample_size_int - int(medoids.size)
        if medoid_route and medoids is not None
        else sample_size_int
    )
    if random_draw_size < 0:
        raise ValueError("negative 'size' argument")
    if resolved_sampling != "strata" and random_draw_size > n_obs:
        raise ValueError("cannot take a sample larger than the population when 'replace = False'")

    expected_unique = {int(k): np.unique(np.asarray(clustering[f"cluster{int(k)}"])) for k in kvals}
    max_clusters = max(len(values) for values in expected_unique.values())
    if sample_size_int < max_clusters:
        raise ValueError(
            "sample_size is too small to preserve every cluster count; "
            f"need at least {max_clusters}"
        )

    _refuse_impossible_design(
        sampling=resolved_sampling,
        sample_size=sample_size_int,
        strata_idx=strata_idx,
        medoids=medoids,
        clustering=clustering,
        kvals=kvals,
    )
    replay = (
        None
        if replay_samples is None
        else _validate_replay_samples(
            replay_samples,
            R=R_int,
            sample_size=sample_size_int,
            n_obs=n_obs,
            sampling=resolved_sampling,
            strata_idx=strata_idx,
            medoids=medoids,
            clustering=clustering,
            kvals=kvals,
        )
    )
    return _BootstrapControls(
        sampling=resolved_sampling,
        strata_idx=strata_idx,
        expected_unique=expected_unique,
        replay_samples=replay,
    )


def _build_bootstrap_worker_context(
    inputs: _BootInputs,
    controls: _BootstrapControls,
    *,
    seed: int,
) -> dict[str, object]:
    return {
        "seed": seed,
        "X": inputs.sequence_matrix,
        "N": int(inputs.sequence_matrix.shape[0]),
        "sample_size": inputs.sample_size,
        "sampling": controls.sampling,
        "strata_idx": controls.strata_idx,
        "medoids_idx": inputs.medoids,
        "seqdist_args": inputs.seqdist_args,
        "void_code": inputs.void_code,
        "kvals": list(inputs.kvals),
        "clustering": dict(inputs.clustering),
        "expected_unique": controls.expected_unique,
        "replay_samples": controls.replay_samples,
    }
