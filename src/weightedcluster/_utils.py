"""Shared utility functions for clustering operations.

This module provides reusable functions to avoid code duplication across the package.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from typing import Optional

import numpy as np
from traminex.diss import weighted_pairwise_sum as _tx_weighted_pairwise_sum

from ._validation import validate_integer_control


def find_medoid(D: np.ndarray, idx: np.ndarray, weights: Optional[np.ndarray] = None) -> int:
    """Find the medoid (observation with minimum average distance) within a subset.

    The medoid is the observation that minimizes the sum of weighted distances
    to all other observations in the subset.

    Parameters
    ----------
    D : np.ndarray
        (N, N) distance matrix
    idx : np.ndarray
        Indices of observations in the subset
    weights : np.ndarray, optional
        Per-observation weights (length N). If None, uniform weights are used.

    Returns
    -------
    int
        Global index of the medoid (within [0, N))

    Raises
    ------
    ValueError
        If idx is empty

    Examples
    --------
    >>> D = np.array([[0, 1, 4], [1, 0, 3], [4, 3, 0]], dtype=float)
    >>> idx = np.array([0, 1])
    >>> find_medoid(D, idx)
    0
    """
    if idx.size == 0:
        raise ValueError("Cannot find medoid of empty subset")

    if idx.size == 1:
        return int(idx[0])

    # Extract submatrix
    subD = D[np.ix_(idx, idx)]

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if weights is None:
            # Unweighted: sum of distances per row
            w_sub = np.ones(idx.size, dtype=float)
            cost = subD.sum(axis=1)
        else:
            # Weighted: broadcast weights across columns
            w_sub = weights[idx]
            cost = (w_sub.reshape(1, -1) * subD).sum(axis=1)

    # Preserve exact-positive objective ordering when finite products or their
    # reduction leave the ordinary binary64 precision window. Keep the risk
    # predicate local: backend-dispatch tests deliberately replace the fallback
    # module with a narrow test double.
    positive_mask = (w_sub[:, None] > 0.0) & (subD > 0.0)
    exact_required = False
    if np.any(positive_mask):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            products = w_sub[:, None] * subD
        exact_required = bool(
            np.any(
                positive_mask
                & ((products == 0.0) | ~np.isfinite(products) | (products < np.finfo(float).tiny))
            )
        )
        if not exact_required:
            _, weight_exponents = np.frexp(w_sub)
            _, distance_exponents = np.frexp(subD)
            product_exponents = (weight_exponents[:, None] + distance_exponents)[positive_mask]
            count = max(1, int(idx.size))
            rounding_window = 52 - (count - 1).bit_length()
            overflow_exponent = np.frexp(np.finfo(float).max / count)[1]
            exact_required = bool(
                int(np.max(product_exponents)) >= overflow_exponent
                or int(np.max(product_exponents)) - int(np.min(product_exponents))
                >= rounding_window
            )

    if exact_required:
        from .quality import (
            _exact_positive_float_product_component,
            _sum_dyadic_components,
        )

        exact_costs = [
            _sum_dyadic_components(
                [
                    _exact_positive_float_product_component(float(weight), float(distance))
                    for weight, distance in zip(w_sub, row, strict=True)
                    if weight > 0.0 and distance > 0.0
                ]
            )
            for row in subD
        ]
        medoid_local = 0
        for candidate in range(1, len(exact_costs)):
            left_integer, left_exponent = exact_costs[candidate]
            right_integer, right_exponent = exact_costs[medoid_local]
            common_exponent = min(left_exponent, right_exponent)
            if left_integer << (left_exponent - common_exponent) < right_integer << (
                right_exponent - common_exponent
            ):
                medoid_local = candidate
        return int(idx[medoid_local])

    medoid_local = int(np.argmin(cost))
    return int(idx[medoid_local])


def pairwise_sum(D: np.ndarray, idx: np.ndarray) -> float:
    """Compute sum of pairwise distances within a subset.

    Delegates to traminex's ``weighted_pairwise_sum`` (unit weights) — the
    R-anchored weighted-inertia primitive that owns this maths family-wide
    (migration plan Phase 2.5 / DUPLICATES A5–A8).

    Parameters
    ----------
    D : np.ndarray
        (N, N) distance matrix
    idx : np.ndarray
        Indices of observations in the subset

    Returns
    -------
    float
        Sum of all pairwise distances (upper triangle only, no diagonal)

    Examples
    --------
    >>> D = np.array([[0, 1, 4], [1, 0, 3], [4, 3, 0]], dtype=float)
    >>> pairwise_sum(D, np.array([0, 1, 2]))
    8.0
    """
    return _tx_weighted_pairwise_sum(D, idx)


def generate_random_seed(base_seed: Optional[int], offset: int = 0, *path: int) -> int:
    """Generate a structured child seed for reproducible parallel operations.

    Parameters
    ----------
    base_seed : int or None
        Base random seed. If None, generates a truly random seed.
    offset : int
        First non-negative stream-path component.
    *path : int
        Additional non-negative components for nested stream identities.

    Returns
    -------
    int
        Derived seed value

    Examples
    --------
    >>> generate_random_seed(42, 5) == generate_random_seed(42, 5)
    True
    >>> generate_random_seed(42, 5) != generate_random_seed(43, 4)
    True
    >>> seed = generate_random_seed(None, 0)
    >>> isinstance(seed, int)
    True
    """
    components = [validate_integer_control(offset, name="offset")]
    components.extend(
        validate_integer_control(value, name=f"path[{index}]") for index, value in enumerate(path)
    )
    if any(component < 0 for component in components):
        raise ValueError("offset and path components must be non-negative")
    if base_seed is None:
        root = int(np.random.SeedSequence().generate_state(1, dtype=np.uint32)[0])
    else:
        root = validate_integer_control(base_seed, name="base_seed")
        if root < 0:
            raise ValueError("base_seed must be non-negative")
    sequence = np.random.SeedSequence([root, *components])
    # Several compiled/R-facing consumers require a signed 32-bit seed.
    return int(sequence.generate_state(1, dtype=np.uint32)[0] & np.uint32(0x7FFFFFFF))


class IndependentCopy:
    """``copy()`` returns an independent result of the same class.

    ``dict.copy`` returned a plain ``dict`` (dropping ``r_class``,
    ``row_names`` and ``column_names``) or shared the column lists and the
    ``additions`` mapping with the original, so editing the copy edited the
    original (2026-11-22 integrated audit, L41).
    """

    def copy(self):  # type: ignore[override]
        return copy.deepcopy(self)


_R_MAX_DIGITS = 308
_R_DBL_DIG = 15
_R_LOG10_2 = 0.301029995663981195213738894724


def _r_pow_di(base: float, exponent: int) -> float:
    """R's ``R_pow_di``: an integer power by repeated squaring, then a reciprocal."""
    result = 1.0
    negative = exponent < 0
    remaining = -exponent if negative else exponent
    while remaining:
        if remaining & 1:
            result *= base
        remaining >>= 1
        if remaining:
            base *= base
    return 1.0 / result if negative else result


def r_round(value: float, digits: int) -> float:
    """R 4.x ``round(x, digits)`` for one finite or non-finite value.

    This ports R 4's ``fround`` (src/nmath/fround.c): the two neighbouring
    decimals ``floor(x * 10^d) / 10^d`` and ``ceil(x * 10^d) / 10^d`` are
    compared by their distances to ``x``, each computed in double precision,
    and an exact tie goes to the even last digit. It is neither NumPy's
    scale-and-rint (10.425 gives 10.42 there, 10.43 in R; 2026-11-22
    integrated audit, L12) nor Python's ``round`` on the exact binary value
    (2032.45 gives 2032.5 there, 2032.4 in R; review finding R2-2). Checked
    equal to live R 4.6.2 on 80,000 values, half of them decimal ties.
    """
    numeric = float(value)
    places = int(digits)
    if not math.isfinite(numeric) or places > _R_MAX_DIGITS + _R_DBL_DIG or numeric == 0.0:
        return numeric
    if places < -_R_MAX_DIGITS:
        return 0.0
    if places == 0:
        return float(round(numeric))
    sign = -1.0 if numeric < 0.0 else 1.0
    x = abs(numeric)
    if _R_LOG10_2 * (0.5 + (math.frexp(x)[1] - 1)) + places > _R_DBL_DIG:
        return numeric
    if places <= _R_MAX_DIGITS:
        pow10 = _r_pow_di(10.0, places)
        x10 = pow10 * x
        i10 = math.floor(x10)
        lower = i10 / pow10
        upper = math.ceil(x10) / pow10
    else:
        extra = _r_pow_di(10.0, places - _R_MAX_DIGITS)
        pow10 = _r_pow_di(10.0, _R_MAX_DIGITS)
        x10 = (x * pow10) * extra
        i10 = math.floor(x10)
        lower = i10 / pow10 / extra
        upper = math.ceil(x10) / pow10 / extra
    up_distance = upper - x
    down_distance = x - lower
    choose_upper = up_distance < down_distance or (up_distance == down_distance and i10 % 2 == 1)
    return sign * (upper if choose_upper else lower)


def _r_nonfinite_text(value: float) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "NaN" if value is not None else "NA"
    if math.isinf(value):
        return "Inf" if value > 0 else "-Inf"
    return None


def r_as_character(value: float) -> str:
    """R 4.x ``as.character`` of one double: up to 15 significant digits.

    Fixed or scientific notation is chosen by width as R's ``format`` does,
    so ``1e5`` gives ``"1e+05"`` and ``12345.68`` stays fixed (2026-11-22
    integrated audit, L26 and L32).
    """
    numeric = float(value)
    text = _r_nonfinite_text(numeric)
    if text is not None:
        return text
    if numeric == 0.0:
        return "0"
    return r_format_numeric_column([numeric], digits=15)[0].strip()


def r_format_numeric_column(values: Sequence[float], digits: int = 7) -> list[str]:
    """Format one numeric column as R's ``formatReal`` does for ``print``.

    Each finite value needs a number of significant digits (at most
    ``digits``); the column then uses the largest number of decimals any value
    needs in fixed notation, or R's scientific form when that is narrower.
    The fixed width is the widest value counting its own sign (R's ``mxsl``),
    so ``c(-4, 93.6, 0, 1e6)`` stays fixed as in R (review finding R2-1).
    ``Inf``, ``-Inf`` and ``NaN`` are spelt as R spells them.
    """
    numbers = [float(value) for value in values]
    finite = [value for value in numbers if math.isfinite(value)]
    if not finite:
        return [_r_nonfinite_text(value) or "" for value in numbers]
    negative = any(value < 0 for value in finite)
    signed_left = []
    right = []
    significant = []
    exponents = []
    for value in finite:
        if value == 0.0:
            kpower, nsig = 0, 1
        else:
            mantissa, exponent = f"{abs(value):.{digits - 1}e}".split("e")
            kpower = int(exponent)
            nsig = max(1, len(mantissa.replace(".", "").rstrip("0")))
        exponents.append(kpower)
        significant.append(nsig)
        signed_left.append(int(value < 0) + (kpower + 1 if kpower >= 0 else 1))
        right.append(max(0, nsig - kpower - 1))
    decimals = max(right)
    fixed_width = max(signed_left) + decimals + (1 if decimals > 0 else 0)
    mantissa_digits = max(significant) - 1
    exponent_extra = 2 if max(abs(e) for e in exponents) >= 100 else 1
    scientific_width = int(negative) + (mantissa_digits > 0) + mantissa_digits + 4 + exponent_extra
    texts = []
    for value in numbers:
        special = _r_nonfinite_text(value)
        if special is not None:
            texts.append(special)
        elif fixed_width <= scientific_width:
            texts.append(f"{value:.{decimals}f}")
        else:
            texts.append(f"{value:.{mantissa_digits}e}")
    return texts


def r_print_table(
    row_names: Sequence[str] | None,
    columns: Sequence[tuple[str, Sequence[str]]],
) -> str:
    """Lay out pre-formatted columns as R's ``print.data.frame`` does.

    Row names are left-aligned under a blank header; every column is
    right-aligned to the wider of its header and values, one space apart.
    """
    headers = [str(name) for name, _values in columns]
    cells = [[str(text) for text in values] for _name, values in columns]
    widths = [
        max([len(header)] + [len(text) for text in column])
        for header, column in zip(headers, cells, strict=True)
    ]
    n_rows = len(cells[0]) if cells else 0
    names = [str(name) for name in row_names] if row_names is not None else None
    name_width = max((len(name) for name in names), default=0) if names is not None else 0
    prefix = " " * name_width + " " if names is not None else ""
    lines = [
        prefix
        + " ".join(header.rjust(width) for header, width in zip(headers, widths, strict=True))
    ]
    for row in range(n_rows):
        start = names[row].ljust(name_width) + " " if names is not None else ""
        lines.append(
            start
            + " ".join(
                column[row].rjust(width) for column, width in zip(cells, widths, strict=True)
            )
        )
    return "\n".join(lines)
