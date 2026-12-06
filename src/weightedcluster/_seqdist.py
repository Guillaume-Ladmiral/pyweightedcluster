"""Sequence distances — delegated to traminex (MIGRATION_PLAN.md Phase 1 / A1).

This project no longer computes HAM / OM / LCS / DHD distances itself: those are
owned by traminex, the family's R-validated (TraMineR 2.2-14) base, and reached
here through ``traminex.distances.pairwise`` /
``traminex.distances.pairwise_between_sets``. The thin layer below only maps this
project's ``(metric, normalize)`` API onto traminex's method/``norm`` vocabulary;
it does no distance arithmetic of its own.

Normalization semantics are pinned against R in
``tests/test_phase1_a1_distances_traminex_parity.py`` and
``tests/test_fix_20261122_distances.py``. The helpers take ``norm`` (or the
historical Boolean ``normalize``) with three forms, where L is the compared
(void-deleted) length and l1, l2 the lengths of a pair:

============  =========================  ==========================  ======================
metric        ``"none"``                 low-level ``"length"``      R ``"maxlength"``
                                         (``normalize=True``)
============  =========================  ==========================  ======================
HAM           mismatch-cost sum          sum / L                     sum / (L * max cost)
OM            raw OM                     raw / max(l1, l2)           raw / (max(l1,l2) * indel)
LCS           |a|+|b|-2lcs               raw / (l1 + l2)             raw / max(l1, l2)
DHD           cost sum                   sum / L                     sum / sum_t max cost_t
OMSPELL       raw                        R maxlength                 R maxlength
============  =========================  ==========================  ======================

For OM with a per-state indel vector R normalizes with the largest indel. For
unit-cost HAM, OM with indel 1 and equal lengths the low-level and R forms
coincide; elsewhere only ``"maxlength"`` gives R's maxlength (2026-11-22 integrated audit,
M1, where the CLARA family had used the low-level form or a ``1/L`` scale).

Normalization is workflow/configuration dependent: every public workflow
reads ``seqdist_args`` through :func:`normalize_seqdist_config`, whose
vocabulary is ``none`` and ``maxlength`` with ``length`` accepted as
traminex's alias of ``maxlength`` (``normalize=False``/``normalize=True`` in
``seqdist_args`` select them); the low-level form above is reachable only
through these private helpers. No workflow applies an explicit ``1/L`` scale
any longer.
HAM is computed as DHD with a unit off-diagonal substitution matrix so the raw
form is the exact integer mismatch sum (R ``norm="none"``).

``void`` is the structural end-of-sequence code of a variable-length traminex
``STSList``. It is forwarded to traminex, which deletes it before every
distance as TraMineR's ``seqdist`` does; without it the padding would be
compared as an ordinary state (2026-11-22 integrated audit, H1).

DHD here is *position-cost-weighted Hamming* (this project's historical meaning),
served by traminex's explicit-``subm`` DHD path:
``substitution_costs=None`` -> unit costs (plain Hamming); a ``(S, S)`` matrix ->
R ``seqdist(method="HAM", sm=...)``; a ``(T, S, S)`` array ->
R ``seqdist(method="DHD", sm=...)``.
Its normalized form divides these explicit costs by the fixed sequence length;
it does not fit marginal-frequency DHD costs or apply their maximum-cost bound.

OMSPELL is the R-faithful TraMineR OMspell (traminex ``method="OMSPELL"``):
spell durations enter as ``dur**tpow - 1`` (``tpow=1``) and ``timecost`` is R's
``expcost``. ``normalize=True`` == R ``norm="maxlength"``, ``normalize=False`` ==
``norm="none"``. (The pre-migration local OMspell omitted the ``-1`` duration
shift and was not R-faithful; no test pinned its values.)
"""

from __future__ import annotations

import numpy as np

# traminex is a declared runtime dependency (see pyproject.toml). It is the
# single, R-golden-tested home for sequence distances in this family.
from traminex.distances import pairwise as _tx_pairwise
from traminex.distances import pairwise_between_sets as _tx_pairwise_between

from ._metrics import normalize_metric

_SEQDIST_CONFIG_KEYS = frozenset(
    {
        "method",
        "metric",
        "norm",
        "normalize",
        "indel",
        "substitution_costs",
        "sm",
        "timecost",
        "time_cost",
    }
)
_SEQDIST_ALIAS_GROUPS = (
    ("method", "metric"),
    ("substitution_costs", "sm"),
    ("timecost", "time_cost"),
    ("norm", "normalize"),
)


def _alias_values_equal(group: tuple[str, str], left: object, right: object) -> bool:
    if group == ("method", "metric"):
        try:
            return normalize_metric(str(left))[0] == normalize_metric(str(right))[0]
        except ValueError:
            return False
    if group == ("norm", "normalize"):

        def canonical_norm(value: object, *, boolean: bool) -> str:
            if boolean:
                if not isinstance(value, (bool, np.bool_)):
                    return "<invalid>"
                return "maxlength" if bool(value) else "none"
            text = str(value).strip().lower()
            return "maxlength" if text == "length" else text

        return canonical_norm(left, boolean=False) == canonical_norm(right, boolean=True)
    try:
        return bool(np.array_equal(np.asarray(left), np.asarray(right), equal_nan=True))
    except TypeError:
        return left == right


_UNSUPPORTED_NORM_MESSAGE = (
    "seqdist_args['norm'] must be one of none, length or maxlength (length is an alias "
    "of R's maxlength); R's gmean, maxdist, YujianBo and auto are not supported by this "
    "distance path"
)
_SUPPORTED_HELPER_NORMS = ("none", "length", "maxlength")


def _validated_indel(value: object, *, method: str) -> float | np.ndarray:
    """Validate an OM-family indel: a number, or for OM a state-dependent vector.

    A Boolean is not a cost (2026-11-22 integrated audit, L43). TraMineR's OM
    accepts one indel cost per state; traminex's public distance path supports
    that vector for OM, so it is accepted there and refused, by name, elsewhere.
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("seqdist_args['indel'] must be a number, not a Boolean")
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as e:  # pragma: no cover - defensive
        raise ValueError("seqdist_args['indel'] must be numeric") from e
    if array.dtype == np.bool_:
        raise ValueError("seqdist_args['indel'] must be numeric, not Boolean values")
    if array.dtype.kind not in "iuf":
        # R's seqdist refuses a non-numeric indel ("'indel' invalid type or unknown
        # value"); a string such as "1" was converted (2026-11-22 fix cycle, NEW-5).
        raise ValueError("seqdist_args['indel'] must be numeric")
    if array.ndim == 1:
        if method != "OM":
            raise ValueError(
                f"seqdist_args['indel']: a vector indel (one cost per state) is supported "
                f"only for method OM, not {method}"
            )
        try:
            vector = np.asarray(array, dtype=float)
        except (TypeError, ValueError) as e:
            raise ValueError("seqdist_args['indel'] must contain numbers") from e
        if vector.size == 0 or not np.all(np.isfinite(vector)):
            raise ValueError("seqdist_args['indel'] must contain finite numbers")
        if np.any(vector < 0):
            raise ValueError("seqdist_args['indel'] must be non-negative")
        return vector.copy()
    if array.ndim != 0:
        raise ValueError(
            "seqdist_args['indel'] must be a number or, for OM, a vector of per-state costs"
        )
    try:
        indel = float(array)
    except (TypeError, ValueError) as e:
        raise ValueError("seqdist_args['indel'] must be numeric") from e
    if not np.isfinite(indel):
        raise ValueError("seqdist_args['indel'] must be finite")
    if indel < 0:
        raise ValueError("seqdist_args['indel'] must be non-negative")
    return indel


def normalize_seqdist_config(
    seqdist_args: dict | None,
    *,
    default_method: str = "HAM",
    allow_named_costs: bool = False,
) -> dict[str, object]:
    """Normalize seqdist-style configuration to backend distance arguments.

    Parameters
    ----------
    seqdist_args : dict or None
        User-provided distance arguments. Supports R-style aliases such as `sm`
        for substitution costs.
    default_method : str, optional
        Default distance method when `seqdist_args` is None or does not include
        a method.
    allow_named_costs : bool, optional
        Accept an R cost-method name (``"TRATE"``, ``"CONSTANT"``, ...) as the
        substitution costs. Only callers that forward the configuration to
        traminex's R-facing ``seqdist`` (``bootclustrange``) may set it.

    Returns
    -------
    dict
        Normalized config with keys: `method`, `metric`, `indel` (a float, or
        for OM a per-state float vector), `substitution_costs`, `timecost`,
        `norm` (``"none"`` or ``"maxlength"``) and `normalize`.
    """
    if seqdist_args is None:
        raw: dict[str, object] = {}
    elif isinstance(seqdist_args, dict):
        raw = dict(seqdist_args)
    else:
        raise TypeError("seqdist_args must be a dict or None")

    unknown = sorted(set(raw) - _SEQDIST_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"seqdist_args contains unsupported keys: {unknown}")
    for aliases in _SEQDIST_ALIAS_GROUPS:
        supplied = [name for name in aliases if name in raw]
        if len(supplied) > 1 and not _alias_values_equal(
            aliases, raw[supplied[0]], raw[supplied[1]]
        ):
            raise ValueError(f"seqdist_args contains conflicting aliases: {supplied}")

    method_in = raw.get("method", raw.get("metric", default_method))
    method, metric = normalize_metric(str(method_in))

    substitution_costs = raw.get("substitution_costs", raw.get("sm", None))

    if "indel" in raw and method not in ("OM", "OMSPELL"):
        raise ValueError(f"seqdist_args['indel'] is not supported for method {method}")
    if substitution_costs is not None and method not in ("HAM", "DHD", "OM", "OMSPELL"):
        raise ValueError(f"seqdist_args['substitution_costs'] is not supported for method {method}")
    if isinstance(substitution_costs, (str, np.str_)) and not allow_named_costs:
        # R's seqdist accepts a cost-method name here; the seqclararange family
        # computes its distances through the low-level traminex path, which takes
        # numeric costs only (2026-11-22 integrated audit, L20).
        raise ValueError(
            f"seqdist_args['substitution_costs'] = {str(substitution_costs)!r} names an R "
            "cost method, which this function does not accept; pass a numeric scalar, an "
            "(S, S) cost matrix or a (T, S, S) cost array instead, for example one computed "
            "with traminex.seqsubm (R's seqclararange recomputes data-fitted costs such as "
            "'TRATE' on every subsample, which is not reproduced here)"
        )
    if substitution_costs is not None and not isinstance(substitution_costs, (str, np.str_)):
        # R's seqdist refuses logical and character costs ("REAL() can only be
        # applied to a 'numeric'"), as it refuses such an indel (NEW-5); NumPy's
        # float conversion accepted them (2026-11-22 fix cycle, NEW-26).
        if (
            isinstance(substitution_costs, (bool, np.bool_))
            or np.asarray(substitution_costs).dtype.kind not in "iuf"
        ):
            raise ValueError(
                "seqdist_args['substitution_costs'] must be numeric: a number, an (S, S) "
                "matrix or a (T, S, S) array, not Boolean or text values"
            )
    supplied_timecost = raw.get("timecost", raw.get("time_cost", None))
    if supplied_timecost is not None and method != "OMSPELL":
        raise ValueError(f"seqdist_args['timecost'] is not supported for method {method}")
    if method == "DHD" and substitution_costs is None and not allow_named_costs:
        # R's seqdist(method="DHD") without sm uses the data-fitted "TRATE" costs,
        # which R's seqclararange refits on every subsample; the adapter used unit
        # costs (plain Hamming) without saying so (2026-11-22 fix cycle, NEW-4).
        raise ValueError(
            "seqdist_args for method DHD needs explicit substitution costs here: R's "
            "default DHD costs are the data-fitted 'TRATE' costs, which R's seqclararange "
            "refits on every subsample and which are not reproduced here; pass a (T, S, S) "
            "cost array, for example one computed with traminex.seqsubm, or use method HAM "
            "for unit costs"
        )

    indel: float | np.ndarray = 1.0
    if method in ("OM", "OMSPELL"):
        indel = _validated_indel(raw.get("indel", 1.0), method=method)

    timecost = None
    if method == "OMSPELL":
        tc_raw = supplied_timecost
        if tc_raw is not None:
            if isinstance(tc_raw, (bool, np.bool_, str, bytes, np.str_)):
                # R refuses a logical or character expcost (NEW-26).
                raise ValueError("seqdist_args['timecost'] must be numeric, not Boolean or text")
            try:
                timecost = float(tc_raw)
            except (TypeError, ValueError) as e:
                raise ValueError("seqdist_args['timecost'] must be numeric") from e
            if not np.isfinite(timecost):
                raise ValueError("seqdist_args['timecost'] must be finite")

    if "norm" in raw:
        norm = str(raw["norm"]).strip().lower()
    elif "normalize" in raw:
        if not isinstance(raw["normalize"], (bool, np.bool_)):
            raise ValueError("seqdist_args['normalize'] must be a boolean")
        norm = "maxlength" if bool(raw["normalize"]) else "none"
    else:
        norm = "none"
    if norm not in {"none", "length", "maxlength"}:
        raise ValueError(_UNSUPPORTED_NORM_MESSAGE)
    # ``length`` is traminex's R-facing alias of R ``maxlength`` (traminex.seqdist,
    # distances/_normalization.py), which bootclustrange forwards to; give it the
    # same meaning in every workflow that reads this configuration.
    if norm == "length":
        norm = "maxlength"

    if method in ("OM", "OMSPELL") and substitution_costs is None and not allow_named_costs:
        # R's seqdist requires sm for OM and OMspell, so R's seqclararange stops,
        # as bootclustrange and seqnullcqi (traminex's R-facing seqdist) do here;
        # the adapter assumed a constant cost of 2 without saying so (2026-11-22
        # fix cycle, NEW-25). Checked last, so an invalid argument is named first.
        raise ValueError(
            f"subm must be specified for method {method} (TraMineR: \"'sm' must be "
            'specified"); pass a numeric scalar, an (S, S) cost matrix or a (T, S, S) cost '
            "array, for example one computed with traminex.seqsubm"
        )

    return {
        "method": method,
        "metric": metric,
        "indel": indel,
        "substitution_costs": substitution_costs,
        "timecost": timecost,
        "norm": norm,
        "normalize": norm != "none",
    }


def _seq_length(X: np.ndarray) -> int:
    return int(X.shape[1]) if X.ndim == 2 and X.shape[1] > 0 else 0


def _as_int32_sequences(X: np.ndarray) -> np.ndarray:
    """Keep integer narrowing from bypassing the provider's state-code domain."""
    if X.dtype.kind in "iu" and X.size:
        if int(X.min()) < 0 or int(X.max()) > np.iinfo(np.int32).max:
            raise ValueError("sequence state codes must be non-negative and fit a 32-bit integer")
    return np.asarray(X, dtype=np.int32)


def _validate_observed_substitution_costs(
    seqdata: np.ndarray,
    substitution_costs: object,
    *,
    method: str,
) -> None:
    """Reject non-finite costs that an observed state pair can reach.

    Fixed costs are reachable for every state observed anywhere in the input.
    Position-dependent costs are reachable only for states observed at the
    corresponding position.  Shape/domain validation remains owned by the
    traminex provider; this guard only improves non-finite failure timing while
    preserving intentional infinities for unobserved states.
    """

    method_name = str(method).upper()
    if method_name not in {"HAM", "DHD"}:
        return
    costs = np.asarray(substitution_costs, dtype=float)
    if costs.ndim == 0:
        finite = bool(np.isfinite(costs.item()))
    else:
        sequences = np.asarray(seqdata)
        if sequences.ndim != 2 or costs.ndim not in {2, 3}:
            return
        try:
            integer_sequences = np.asarray(sequences, dtype=int)
        except (TypeError, ValueError):
            return
        if costs.ndim == 2:
            if costs.shape[0] != costs.shape[1]:
                return
            states = np.unique(integer_sequences)
            states = states[(states >= 0) & (states < costs.shape[0])]
            finite = bool(states.size == 0 or np.all(np.isfinite(costs[np.ix_(states, states)])))
        else:
            if costs.shape[0] != integer_sequences.shape[1] or costs.shape[1] != costs.shape[2]:
                return
            finite = True
            for position in range(integer_sequences.shape[1]):
                states = np.unique(integer_sequences[:, position])
                states = states[(states >= 0) & (states < costs.shape[1])]
                if states.size and not np.all(np.isfinite(costs[position][np.ix_(states, states)])):
                    finite = False
                    break
    if not finite:
        raise ValueError(f"{method_name} substitution costs for observed states must be finite")


def _dhd_subm(X: np.ndarray, substitution_costs, *, method: str) -> np.ndarray:
    """Resolve this project's DHD substitution costs to an explicit traminex subm.

    ``None`` -> unit off-diagonal matrix (plain Hamming, cost 1 per mismatch).
    A 2D ``(S, S)`` or 3D ``(T, S, S)`` array is passed straight through.
    """
    if substitution_costs is None:
        K = int(np.asarray(X).max()) + 1 if np.asarray(X).size else 1
        M = np.ones((max(K, 1), max(K, 1)), dtype=float)
        np.fill_diagonal(M, 0.0)
        return M
    resolved = np.asarray(substitution_costs, dtype=float)
    _validate_observed_substitution_costs(X, resolved, method=method)
    return _neutralize_unreachable_costs(X, resolved)


def _neutralize_unreachable_costs(X: np.ndarray, costs: np.ndarray) -> np.ndarray:
    """Give the provider 0 where a non-finite cost can be reached by no observed pair.

    This project keeps infinite costs for unobserved states permitted
    (:func:`_validate_observed_substitution_costs`). traminex's explicit-cost DHD,
    as R's DHD, refuses any non-finite cost. A distance reads ``costs[a, b]``
    (or ``costs[t, a, b]``) only for states ``a`` and ``b`` observed (at position
    ``t``), so an entry outside those never enters a distance, and replacing it
    leaves every value unchanged. Inconsistent shapes are passed on unchanged for
    the provider to refuse.
    """
    if costs.ndim not in (2, 3) or np.all(np.isfinite(costs)):
        return costs
    sequences = np.asarray(X)
    if sequences.ndim != 2 or costs.shape[-1] != costs.shape[-2]:
        return costs
    try:
        codes = np.asarray(sequences, dtype=int)
    except (TypeError, ValueError):
        return costs
    size = costs.shape[-1]
    reachable = np.zeros(costs.shape, dtype=bool)
    if costs.ndim == 2:
        states = np.unique(codes)
        states = states[(states >= 0) & (states < size)]
        reachable[np.ix_(states, states)] = True
    else:
        if costs.shape[0] != codes.shape[1]:
            return costs
        for position in range(codes.shape[1]):
            states = np.unique(codes[:, position])
            states = states[(states >= 0) & (states < size)]
            reachable[position][np.ix_(states, states)] = True
    neutral = costs.copy()
    neutral[~reachable & ~np.isfinite(neutral)] = 0.0
    return neutral


def _resolve_helper_norm(normalize: bool, norm: str | None) -> str:
    """Map the helper's ``normalize``/``norm`` arguments to one normalization mode.

    ``norm=None`` keeps the historical Boolean form: ``normalize=True`` is the
    low-level ``length`` form tabulated in the module docstring. ``"maxlength"``
    is R's ``maxlength`` (2026-11-22 integrated audit, M1).
    """
    if norm is None:
        return "length" if normalize else "none"
    value = str(norm).strip().lower()
    if value not in _SUPPORTED_HELPER_NORMS:
        raise ValueError(_UNSUPPORTED_NORM_MESSAGE)
    return value


def _indel_argument(indel: float | np.ndarray) -> float | np.ndarray:
    array = np.asarray(indel, dtype=float)
    return float(array) if array.ndim == 0 else array


def _void_kwargs(void: int | None) -> dict[str, int]:
    """traminex deletes the structural void code before a distance (TraMineR seqdist)."""
    return {} if void is None else {"void": int(void)}


def _effective_length(X: np.ndarray, void: int | None) -> int:
    """Length of the compared (void-deleted) sequences for HAM/DHD.

    HAM and DHD are defined only for sequences of one length; traminex refuses
    other input before this is used, so the first row's length is the length.
    """
    if X.ndim != 2 or X.shape[0] == 0:
        return 0
    if void is None:
        return int(X.shape[1])
    return int(np.sum(X[0] != int(void)))


def _hamming_maxdist(subm: np.ndarray, length: int) -> float:
    """R's HAM/DHD maximum distance: the sum over positions of the largest cost.

    TraMineR ``seqdist.R``: ``max.cost <- max.cost + max(sm[, , i])`` for each
    position, a fixed cost matrix being replicated over positions for HAM; the
    C++ ``DHDdistance`` then divides by it for ``maxlength``.
    """
    costs = np.asarray(subm, dtype=float)
    if costs.ndim == 3:
        layers = costs[:length].reshape(min(length, costs.shape[0]), -1)
        return float(np.sum(np.max(layers, axis=1))) if layers.size else 0.0
    return float(length) * (float(np.max(costs)) if costs.size else 0.0)


def _fixed_position_sequences(
    arrays: list[np.ndarray], void: int | None, method: str
) -> list[np.ndarray]:
    """Delete void padding for HAM/DHD, which R defines only for equal lengths.

    TraMineR deletes the void before HAM/DHD and stops when the remaining
    lengths differ. Doing so here keeps the static-cost path for a sequence
    object stored wider than its equal-length sequences; forwarding the void
    to traminex required a time-varying cost array instead (review finding
    R1-1 of the 2026-11-22 fix cycle).
    """
    if void is None:
        return arrays
    code = int(void)
    rows_by_array = [[row[row != code] for row in np.asarray(array)] for array in arrays]
    lengths = {len(row) for rows in rows_by_array for row in rows}
    if len(lengths) > 1:
        raise ValueError(f"{method} is not defined for sequences of different length")
    width = lengths.pop() if lengths else 0
    return [
        (
            np.vstack(rows).astype(np.int32, copy=False)
            if rows
            else np.empty((0, width), dtype=np.int32)
        )
        for rows in rows_by_array
    ]


def _fixed_position_costs(subm: np.ndarray, length: int) -> np.ndarray:
    """Keep a time-varying cost array's first ``length`` positions (void at the end)."""
    costs = np.asarray(subm, dtype=float)
    return costs[:length] if costs.ndim == 3 and costs.shape[0] > length else costs


def _divide_or_zero(D: np.ndarray, divisor: float) -> np.ndarray:
    # TraMineR's normalizeDistance returns 0 for a zero raw distance and for a
    # zero maximum distance, so a zero divisor leaves only zero distances at 0.
    D = np.asarray(D, dtype=float)
    return D / divisor if divisor > 0 else np.zeros_like(D)


def sequences_distance(
    X: np.ndarray,
    *,
    metric: str = "HAM",
    normalize: bool = True,
    indel: float | np.ndarray = 1.0,
    substitution_costs=None,
    timecost: float | None = None,
    norm: str | None = None,
    void: int | None = None,
) -> np.ndarray:
    """Square distance matrix through traminex's low-level public distance API.

    ``norm`` selects ``"none"``, the low-level ``"length"`` form (the default
    ``normalize=True``) or R's ``"maxlength"``. ``void`` is the structural
    end-of-sequence code of a variable-length ``STSList``; traminex deletes it
    before the distance, as TraMineR's ``seqdist`` does.
    """
    X = np.asarray(X)
    method, _alias = normalize_metric(str(metric))
    mode = _resolve_helper_norm(normalize, norm)
    Xi = _as_int32_sequences(X)
    vk = _void_kwargs(void)
    indel_arg = _indel_argument(indel)

    if method in ("HAM", "DHD"):
        # Hamming == DHD with unit mismatch costs: exact integer mismatch sum.
        (Xf,) = _fixed_position_sequences([Xi], void, method)
        length = int(Xf.shape[1])
        subm = _fixed_position_costs(_dhd_subm(Xf, substitution_costs, method=method), length)
        D = _tx_pairwise(Xf, method="DHD", subm=subm)
        if mode == "length":
            return _divide_or_zero(D, float(length))
        if mode == "maxlength":
            return _divide_or_zero(D, _hamming_maxdist(subm, length))
        return D
    if method == "OM":
        subm = 2.0 if substitution_costs is None else np.asarray(substitution_costs, dtype=float)
        D = _tx_pairwise(
            Xi,
            method="OM",
            indel=indel_arg,
            subm=subm,
            norm=None if mode == "none" else "length",
            **vk,
        )
        if mode == "maxlength":
            # R: raw / (max(length) * indel), with the largest indel for a vector
            # (OMdistance.cpp, seqdist.R ``params[["indel"]] <- max(indel)``);
            # traminex's low-level ``length`` form is raw / max(length).
            return _divide_or_zero(D, float(np.max(indel_arg)))
        return D
    if method == "LCS":
        if mode == "maxlength":
            # R computes LCS as OM with indel 1 and substitution cost 2
            # (seqdist.R), so maxlength is raw / max(length).
            return _tx_pairwise(Xi, method="OM", indel=1.0, subm=2.0, norm="length", **vk)
        return _tx_pairwise(Xi, method="LCS", norm=None if mode == "none" else "length", **vk)
    if method == "OMSPELL":
        subm = 2.0 if substitution_costs is None else np.asarray(substitution_costs, dtype=float)
        return _tx_pairwise(
            Xi,
            method="OMSPELL",
            indel=indel_arg,
            subm=subm,
            expcost=0.0 if timecost is None else float(timecost),
            tpow=1.0,
            norm=None if mode == "none" else "maxlength",
            **vk,
        )
    raise NotImplementedError("Unsupported metric: %s" % metric)


def sequences_distance_between(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    metric: str = "HAM",
    normalize: bool = True,
    indel: float | np.ndarray = 1.0,
    substitution_costs=None,
    timecost: float | None = None,
    norm: str | None = None,
    void: int | None = None,
) -> np.ndarray:
    """Rectangular counterpart of :func:`sequences_distance` (rows of ``X`` first)."""
    X = np.asarray(X)
    Y = np.asarray(Y)
    method, _alias = normalize_metric(str(metric))
    mode = _resolve_helper_norm(normalize, norm)
    Xi = _as_int32_sequences(X)
    Yi = _as_int32_sequences(Y)
    vk = _void_kwargs(void)
    indel_arg = _indel_argument(indel)

    if method in ("HAM", "DHD"):
        Xf, Yf = _fixed_position_sequences([Xi, Yi], void, method)
        length = int(Xf.shape[1])
        subm = _fixed_position_costs(
            _dhd_subm(np.vstack([Xf, Yf]), substitution_costs, method=method), length
        )
        D = _tx_pairwise_between(Xf, Yf, method="DHD", subm=subm)
        if mode == "length":
            return _divide_or_zero(D, float(length))
        if mode == "maxlength":
            return _divide_or_zero(D, _hamming_maxdist(subm, length))
        return D
    if method == "OM":
        subm = 2.0 if substitution_costs is None else np.asarray(substitution_costs, dtype=float)
        D = _tx_pairwise_between(
            Xi,
            Yi,
            method="OM",
            indel=indel_arg,
            subm=subm,
            norm=None if mode == "none" else "length",
            **vk,
        )
        if mode == "maxlength":
            return _divide_or_zero(D, float(np.max(indel_arg)))
        return D
    if method == "LCS":
        if mode == "maxlength":
            return _tx_pairwise_between(
                Xi, Yi, method="OM", indel=1.0, subm=2.0, norm="length", **vk
            )
        return _tx_pairwise_between(
            Xi, Yi, method="LCS", norm=None if mode == "none" else "length", **vk
        )
    if method == "OMSPELL":
        subm = 2.0 if substitution_costs is None else np.asarray(substitution_costs, dtype=float)
        return _tx_pairwise_between(
            Xi,
            Yi,
            method="OMSPELL",
            indel=indel_arg,
            subm=subm,
            expcost=0.0 if timecost is None else float(timecost),
            tpow=1.0,
            norm=None if mode == "none" else "maxlength",
            **vk,
        )
    raise NotImplementedError("Unsupported metric: %s" % metric)
