from __future__ import annotations

# ctypes stays imported: callers and tests reach the shared ICU loader in
# ._r_collation through these process-wide module objects.
import ctypes  # noqa: F401
import ctypes.util  # noqa: F401
import re
from typing import Any

import numpy as np
import pandas as pd
import patsy

from ._r_collation import _icu_collation_api  # noqa: F401
from ._r_collation import r_sort_strings as _r_sort_strings

_R_POWER_PATTERN = re.compile(r"I\(\s*([A-Za-z_]\w*)\s*\^\s*(\d+)\s*\)")
_CALL_PATTERN = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
_IDENTIFIER_PATTERN = re.compile(r"\b[A-Za-z_]\w*\b")
_SIMPLE_RESPONSE_PATTERN = re.compile(r"[A-Za-z_]\w*")
_PATSY_CATEGORICAL_COLUMN_PATTERN = re.compile(r"^([A-Za-z_]\w*)\[(?:T\.)?([^\]]+)\]$")


def _split_formula(formula: str) -> tuple[str, str]:
    if not isinstance(formula, str) or formula.count("~") != 1:
        raise ValueError("formula must be a two-sided formula string")
    lhs, rhs = (part.strip() for part in formula.split("~", maxsplit=1))
    if _SIMPLE_RESPONSE_PATTERN.fullmatch(lhs) is None:
        raise ValueError("formula response must be one untransformed column name")
    if not rhs:
        raise ValueError("formula must contain a right-hand side")
    calls = set(_CALL_PATTERN.findall(rhs))
    unsupported_calls = calls - {"I"}
    if unsupported_calls:
        names = ", ".join(sorted(unsupported_calls))
        raise ValueError(f"unsupported formula function(s): {names}")
    return lhs, rhs


def _translate_formula_rhs(rhs: str) -> str:
    translated = _R_POWER_PATTERN.sub(r"I(\1 ** \2)", rhs)
    if "^" in translated:
        raise ValueError("formula powers are supported only as I(column^integer)")
    return translated


def _r_expression_name(name: str) -> str:
    return re.sub(r"\s*\*\*\s*", "^", name)


def _r_level_name(value: str, *, boolean: bool = False) -> str:
    """R's ``model.matrix`` level suffix: ``TRUE``/``FALSE`` only for a logical.

    patsy renders a Python Boolean level as ``True``/``False``; R renders a
    logical as ``TRUE``/``FALSE`` but keeps the spelling of a character level,
    so a string level ``"True"`` gives ``gTrue`` (2026-11-22 audit, L47).
    """
    if boolean and value == "True":
        return "TRUE"
    if boolean and value == "False":
        return "FALSE"
    return value


def _r_design_column_name(
    name: str,
    *,
    categorical_factors: frozenset[str],
    boolean_factors: frozenset[str] = frozenset(),
) -> str:
    if name == "Intercept":
        return "(Intercept)"

    parts: list[str] = []
    for part in name.split(":"):
        match = _PATSY_CATEGORICAL_COLUMN_PATTERN.fullmatch(part)
        if match is not None and match.group(1) in categorical_factors:
            part = match.group(1) + _r_level_name(
                match.group(2), boolean=match.group(1) in boolean_factors
            )
        parts.append(part)
    return _r_expression_name(":".join(parts))


def _r_value_string(value: Any) -> str:
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        if np.isnan(numeric):
            return "NaN"
        if np.isposinf(numeric):
            return "Inf"
        if np.isneginf(numeric):
            return "-Inf"
        if numeric == 0.0:
            return "0"
        fixed = np.format_float_positional(
            numeric,
            precision=15,
            unique=False,
            fractional=False,
            trim="-",
        )
        scientific = np.format_float_scientific(
            numeric,
            precision=14,
            unique=False,
            trim="-",
            exp_digits=2,
        ).replace(".e", "e")
        return scientific if len(scientific) < len(fixed) else fixed
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return str(int(value))
    if isinstance(value, (bool, np.bool_)):
        return "TRUE" if bool(value) else "FALSE"
    return str(value)


# R's C.UTF-8 collation lives in ._r_collation, shared with wcAggregateCases
# (2026-11-22 integrated audit, L10); the names above are kept for callers.


def _r_character_levels(values: list[Any], *, label: str) -> list[Any]:
    rendered_to_value: dict[str, Any] = {}
    for value in values:
        rendered = _r_value_string(value)
        if rendered in rendered_to_value:
            raise ValueError(f"{label} must remain unique after R string normalization")
        rendered_to_value[rendered] = value
    return [rendered_to_value[name] for name in _r_sort_strings(list(rendered_to_value))]


def _ordered_design(
    rhs: str,
    data: pd.DataFrame,
    *,
    na_action: str = "raise",
) -> tuple[np.ndarray, patsy.DesignInfo, list[int], list[str], list[str], int]:
    """Build one design matrix in the canonical R term and column order.

    ``na_action`` defaults to ``"raise"`` so that this builder and the
    counterfactual rebuild in :func:`_build_from_design_info` agree about
    missing data: they must produce identically shaped matrices, and silently
    discarding a row would break the one-data-row-per-dissimilarity-row
    contract (finding F-16 of the 2026-08-25 audit).  The historical naive
    RARCAT solver passes ``"drop"`` deliberately, because it reproduces R's
    complete-case ``glm`` behaviour and is validated against it.
    """
    if na_action not in {"raise", "drop"}:
        raise ValueError("na_action must be 'raise' or 'drop'")
    matrix = patsy.dmatrix(
        rhs,
        data,
        NA_action=na_action,
        return_type="dataframe",
        eval_env=-1,
    )
    description = patsy.ModelDesc.from_formula("~ " + rhs)
    terms = list(description.rhs_termlist)
    intercept_terms = [term for term in terms if not term.factors]
    non_intercept_terms = [term for term in terms if term.factors]
    ordered_terms = intercept_terms + sorted(
        non_intercept_terms,
        key=lambda term: len(term.factors),
    )
    ordered_positions: list[int] = []
    term_labels: list[str] = []
    for term in ordered_terms:
        term_name = term.name()
        term_slice = matrix.design_info.term_name_slices[term_name]
        ordered_positions.extend(range(term_slice.start, term_slice.stop))
        if term.factors:
            term_labels.append(_r_expression_name(term_name))
    categorical_factors = frozenset(
        factor_info.factor.name()
        for factor_info in matrix.design_info.factor_infos.values()
        if factor_info.type == "categorical"
    )
    boolean_factors = frozenset(
        name
        for name in categorical_factors
        if name in data.columns and pd.api.types.is_bool_dtype(data[name].dtype)
    )
    column_names = [
        _r_design_column_name(
            matrix.design_info.column_names[position],
            categorical_factors=categorical_factors,
            boolean_factors=boolean_factors,
        )
        for position in ordered_positions
    ]
    intercept = int(bool(intercept_terms))
    return (
        np.asarray(matrix, dtype=float)[:, ordered_positions],
        matrix.design_info,
        ordered_positions,
        column_names,
        term_labels,
        intercept,
    )


def _build_from_design_info(
    design_info: patsy.DesignInfo,
    ordered_positions: list[int],
    data: pd.DataFrame,
) -> np.ndarray:
    matrix = patsy.build_design_matrices(
        [design_info],
        data,
        NA_action="raise",
        return_type="matrix",
    )[0]
    return np.asarray(matrix, dtype=float)[:, ordered_positions]


def _base_predictors(rhs: str, data: pd.DataFrame) -> list[str]:
    identifiers = _IDENTIFIER_PATTERN.findall(rhs)
    result: list[str] = []
    for identifier in identifiers:
        if identifier in data.columns and identifier not in result:
            result.append(identifier)
    return result


def _r_design_data(rhs: str, source_data: pd.DataFrame) -> pd.DataFrame:
    """Give patsy R-compatible generated levels without changing source classes."""
    design_data = source_data.copy(deep=True)
    for variable in _base_predictors(rhs, source_data):
        series = source_data[variable]
        if (
            isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(series.dtype)
            or pd.api.types.is_numeric_dtype(series.dtype)
        ):
            continue
        observed = list(pd.unique(series.dropna()))
        if not observed:
            continue
        levels = _r_character_levels(
            observed,
            label=f"factor {variable} levels",
        )
        design_data[variable] = pd.Categorical(
            series,
            categories=levels,
            ordered=False,
        )
    return design_data
