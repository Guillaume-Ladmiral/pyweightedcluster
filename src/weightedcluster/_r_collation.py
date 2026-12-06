"""R's string collation under the supported Ubuntu ``C.UTF-8`` locale.

R 4.6 sorts and orders character data with ICU's root collator when ICU is
available and the collation locale is not ``C``/``POSIX``; this project runs
every R comparison under ``LC_ALL=C.UTF-8``. The helpers here reach that
collator through ``ctypes`` and need no third-party package, so both the
Bayesian design (factor levels) and ``wcAggregateCases`` (case-key order) can
share one implementation (2026-11-22 integrated audit, L10).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import re
from functools import cmp_to_key, lru_cache
from typing import Any


def _icu_collation_api() -> tuple[Any, Any, Any]:
    """The ICU entry points used by R's Ubuntu C.UTF-8 collation, loaded once.

    A failure is remembered too: ``lru_cache`` does not cache an exception, so
    a host without ICU searched for the library again on every collation call
    (about 43 ms each with ``ctypes.util.find_library``; independent review).
    ``_icu_collation_api.cache_clear()`` forgets either outcome.
    """
    loaded = _load_icu_collation_api()
    if isinstance(loaded, str):
        raise RuntimeError(loaded)
    return loaded


@lru_cache(maxsize=1)
def _load_icu_collation_api() -> tuple[Any, Any, Any] | str:
    try:
        return _open_icu_collation_api()
    except RuntimeError as error:
        return str(error)


_icu_collation_api.cache_clear = _load_icu_collation_api.cache_clear  # type: ignore[attr-defined]


def _open_icu_collation_api() -> tuple[Any, Any, Any]:
    """Load the ICU entry points used by R's Ubuntu C.UTF-8 collation."""
    library_name = ctypes.util.find_library("icui18n")
    if library_name is None:
        raise RuntimeError("ICU is required for R-compatible C.UTF-8 collation")
    try:
        library = ctypes.CDLL(library_name)
    except OSError as error:
        raise RuntimeError(
            f"could not load ICU for R-compatible C.UTF-8 collation: {library_name!r}"
        ) from error
    version_match = re.search(r"\.so\.(\d+)", library_name)
    suffix = "" if version_match is None else "_" + version_match.group(1)

    def symbol(name: str) -> Any:
        for candidate in (name + suffix, name):
            try:
                return getattr(library, candidate)
            except AttributeError:
                continue
        raise RuntimeError(f"ICU library {library_name!r} lacks the required {name} entry point")

    open_collator = symbol("ucol_open")
    compare_utf8 = symbol("ucol_strcollUTF8")
    close_collator = symbol("ucol_close")
    open_collator.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32)]
    open_collator.restype = ctypes.c_void_p
    compare_utf8.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
    ]
    compare_utf8.restype = ctypes.c_int32
    close_collator.argtypes = [ctypes.c_void_p]
    close_collator.restype = None
    return open_collator, compare_utf8, close_collator


def r_sort_strings(values: list[str]) -> list[str]:
    """Sort strings as R 4.6 does under the supported Ubuntu C.UTF-8 locale.

    Raises ``RuntimeError`` when ICU is unavailable.
    """
    open_collator, compare_utf8, close_collator = _icu_collation_api()
    status = ctypes.c_int32(0)
    collator = open_collator(b"", ctypes.byref(status))
    if not collator or status.value > 0:
        raise RuntimeError("ICU could not create the root collator required for R C.UTF-8 ordering")

    def compare(left: str, right: str) -> int:
        left_bytes = left.encode("utf-8")
        right_bytes = right.encode("utf-8")
        comparison_status = ctypes.c_int32(0)
        result = compare_utf8(
            collator,
            left_bytes,
            len(left_bytes),
            right_bytes,
            len(right_bytes),
            ctypes.byref(comparison_status),
        )
        if comparison_status.value > 0:
            raise RuntimeError("ICU failed while applying R C.UTF-8 collation")
        return int(result)

    try:
        return sorted(values, key=cmp_to_key(compare))
    finally:
        close_collator(collator)


def r_sort_strings_or_codepoints(values: list[str]) -> list[str]:
    """R's C.UTF-8 order, or code-point order when ICU is unavailable.

    Without ICU, R itself orders strings with the C library's ``strcoll``,
    which under ``C.UTF-8`` is code-point order; the fallback is therefore the
    order R would give on the same host.
    """
    try:
        return r_sort_strings(values)
    except RuntimeError:
        return sorted(values)
