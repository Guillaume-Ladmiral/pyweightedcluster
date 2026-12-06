from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction
from numbers import Real
from typing import Any, Optional

import numpy as np
import pandas as pd

from ._r_collation import r_sort_strings_or_codepoints

_RESULT_FIELDS = ("aggIndex", "aggWeights", "disaggIndex", "disaggWeights")


def _r_display_number(value: float) -> str:
    """Translate R's default scalar ``format`` to a whitespace-free Python string."""
    if np.isnan(value):
        return "NaN"
    if np.isposinf(value):
        return "Inf"
    if np.isneginf(value):
        return "-Inf"
    return format(float(value), ".7g")


@dataclass(frozen=True)
class WCAggregateCasesResult(Mapping[str, np.ndarray]):
    """Typed, mapping-compatible counterpart of R's ``wcAggregateCases`` list.

    ``str(result)`` preserves R's four summary lines while omitting the trailing
    separator spaces produced by ``cat(..., "\\n")``.
    """

    aggIndex: np.ndarray
    aggWeights: np.ndarray
    disaggIndex: np.ndarray
    disaggWeights: np.ndarray

    def __getitem__(self, key: str) -> np.ndarray:
        if key not in _RESULT_FIELDS:
            raise KeyError(key)
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(_RESULT_FIELDS)

    def __len__(self) -> int:
        return len(_RESULT_FIELDS)

    def __str__(self) -> str:
        n_disaggregated = len(self.disaggWeights)
        n_aggregated = len(self.aggWeights)
        average_cases = n_disaggregated / n_aggregated if n_aggregated else float("nan")
        average_weight = float(np.mean(self.aggWeights)) if n_aggregated else float("nan")
        return "\n".join(
            (
                f"Number of disaggregated cases:  {n_disaggregated}",
                f"Number of aggregated cases:  {n_aggregated}",
                f"Average aggregated cases:  {_r_display_number(average_cases)}",
                f"Average (weighted) aggregation:  {_r_display_number(average_weight)}",
            )
        )


def _factor_codes_like_r(series: pd.Series) -> np.ndarray:
    """Return the numeric labels created by R's ``factor`` relabeling loop."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        return np.asarray(series.cat.remove_unused_categories().cat.codes, dtype=int) + 1

    missing = np.asarray(series.isna(), dtype=bool)
    values = series[~missing]
    present = pd.unique(values).tolist()
    if pd.api.types.is_numeric_dtype(values.dtype) or all(
        isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) for value in present
    ):
        # Numbers in an object column are a numeric R vector too (2026-11-22
        # integrated audit, the L2 pattern): order them numerically.
        levels = sorted(present)
    else:
        # R's factor levels follow its collation, ICU's root order under the
        # supported C.UTF-8 locale (2026-11-22 integrated audit, L10).
        strings = list(dict.fromkeys(str(value) for value in present))
        rank = {text: index for index, text in enumerate(r_sort_strings_or_codepoints(strings))}
        levels = sorted(present, key=lambda value: rank[str(value)])
    codes = pd.Categorical(series, categories=levels).codes.astype(int) + 1
    return np.asarray(codes, dtype=int)


def _weight_sum(values: list[float]) -> float:
    if len(values) == 1:
        return float(values[0]) + 0.0
    # Match R's sequential long-double accumulation when it extends binary64.
    # On hosts without the extra range, recover finite intermediate overflows
    # exactly before rounding the final total.
    precision = np.finfo(np.longdouble)
    if precision.nmant > 52 and precision.maxexp > 1024:
        with np.errstate(invalid="ignore", over="ignore"):
            return float(np.cumsum(values, dtype=np.longdouble)[-1]) + 0.0
    if not all(map(math.isfinite, values)):
        return sum(float(value) for value in values if not math.isfinite(value))
    try:
        return math.fsum(values)
    except OverflowError:
        total = sum(map(Fraction, values))
        try:
            return float(total)
        except OverflowError:
            return math.inf if total > 0 else -math.inf


def _as_case_frame(x: Any) -> tuple[pd.DataFrame, Any | None]:
    # Imported unguarded, like the four sibling sites in _boot_inputs, fuzzy,
    # seqclustname and seqnull. traminex is a hard runtime dependency
    # (pyproject.toml), so the handler this replaces was unreachable in any
    # supported installation — and had it ever run, its `STSList = ()` sentinel
    # would have made `isinstance` silently False, quietly failing to recognise
    # sequence objects instead of failing loudly. Finding F-30.
    from traminex import STSList

    if isinstance(x, STSList):
        return pd.DataFrame(np.asarray(x.data).copy()), x
    if isinstance(x, pd.DataFrame):
        return x.copy(deep=True), None

    if isinstance(x, (pd.Series, pd.Categorical)):
        return pd.DataFrame(x), None

    arr = np.asarray(x)
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim != 2:
        raise ValueError("x must be a vector or 2D case table")
    return pd.DataFrame(arr.copy()), None


def wcAggregateCases(
    x,
    weights: Optional[np.ndarray] = None,
    *,
    weighted: bool = True,
) -> WCAggregateCasesResult:
    """Aggregate identical cases (rows), returning indices and aggregated weights.

    This function identifies duplicate rows in the input data and aggregates their weights.
    It's useful for reducing computational complexity when working with datasets that contain
    many identical observations.

    Parameters
    ----------
    x : array-like, pd.DataFrame, or traminex.STSList
        Vector or 2D input data where each row is a case.
    weights : array-like, optional
        Real-valued case weights (length N). Complex weights are rejected because
        downstream sampling and cluster-quality calculations require real masses. If None,
        attached sequence weights or uniform weights of 1.0 are used.
    weighted : bool, default True
        For an STSList only, use its attached weights when ``weights`` is absent.

    Returns
    -------
    WCAggregateCasesResult
        Typed mapping with keys:
        - 'aggIndex': first original indices in R aggregate-key order
        - 'aggWeights': aggregated weights per unique case
        - 'disaggIndex': for each original row, the index in the unique cases
        - 'disaggWeights': the original input weights

    Examples
    --------
    >>> import numpy as np
    >>> from weightedcluster import wcAggregateCases
    >>> # Data with duplicate rows
    >>> X = np.array([[1, 2], [3, 4], [1, 2], [3, 4], [1, 2]])
    >>> result = wcAggregateCases(X)
    >>> result['aggIndex']  # Indices of unique rows
    array([0, 1])
    >>> result['aggWeights']  # Counts of each unique row
    array([3., 2.])

    >>> # With custom weights
    >>> weights = np.array([1.0, 2.0, 1.5, 0.5, 2.0])
    >>> result = wcAggregateCases(X, weights=weights)
    >>> result['aggWeights']  # Sum of weights for each unique row
    array([4.5, 2.5])

    >>> # With pandas DataFrame
    >>> import pandas as pd
    >>> df = pd.DataFrame({'a': [1, 2, 1], 'b': [3, 4, 3]})
    >>> result = wcAggregateCases(df)
    >>> result['aggWeights']
    array([2., 1.])
    """
    if not isinstance(weighted, (bool, np.bool_)):
        raise TypeError("weighted must be a boolean")
    df, sequence_object = _as_case_frame(x)
    N = len(df)
    if N == 0:
        raise ValueError("arguments must have same length")
    if weights is None and sequence_object is not None and weighted:
        weights = sequence_object.weights
    if weights is None:
        w = np.ones(N, dtype=float)
    else:
        raw_weights = np.asarray(weights)
        if raw_weights.dtype.kind not in "buifc":
            raise TypeError("invalid 'type' (character) of argument")
        if np.iscomplexobj(raw_weights):
            raise TypeError("case weights must be real-valued")
        w = np.array(raw_weights, dtype=float, copy=True).reshape(-1)

    factor_columns = [_factor_codes_like_r(column) for _, column in df.items()]
    row_keys = [
        "@@@WC_SEP@@".join(
            "NA" if column[row] == 0 else str(int(column[row])) for column in factor_columns
        )
        for row in range(N)
    ]
    # R groups with aggregate(), whose factor of keys is ordered by R's
    # collation: ICU's root order under C.UTF-8 ("1@..." before "10@..."), not
    # byte order (2026-11-22 integrated audit, L10).
    members: dict[str, list[int]] = {}
    for row, key in enumerate(row_keys):
        members.setdefault(key, []).append(row)
    sorted_keys = r_sort_strings_or_codepoints(list(members))
    first_idx = np.asarray([members[key][0] for key in sorted_keys], dtype=int)
    inverse = np.empty(N, dtype=int)
    agg_w = np.empty(len(sorted_keys), dtype=float)
    for group, key in enumerate(sorted_keys):
        indices = members[key]
        inverse[indices] = group
        agg_w[group] = _weight_sum([w[i] if i < len(w) else math.nan for i in indices])

    return WCAggregateCasesResult(
        aggIndex=first_idx,
        aggWeights=agg_w,
        disaggIndex=inverse,
        disaggWeights=w,
    )
