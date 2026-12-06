"""Regressions for the 2026-11-22 integrated audit, slice I (validation, schemas, provider).

L41 -- result ``.copy()`` is independent and keeps ``r_class``/``row_names``.
L42 -- integer controls: large ints are exact, huge or inexact floats are refused clearly.
L44 -- the provider verifier refuses importable code the commitment does not cover.
"""

from __future__ import annotations

import importlib.machinery
from pathlib import Path

import numpy as np
import pytest

from weightedcluster._validation import validate_integer_control
from weightedcluster.schemas import (
    BootClustrangeResult,
    ClustassocResult,
    ClusteringTable,
    ClustrangeFamilyResult,
    ClustrangeResult,
    LabeledStatsTable,
    SeqClaraResult,
    SeqNullCQIResult,
)

# --------------------------------------------------------------------------- L41


def test_l41_copies_keep_their_class_and_labels():
    cases = [
        ClustrangeResult({"kvals": [2]}, r_class=("clustrange", "list")),
        LabeledStatsTable({"a": [1.0, 2.0]}, row_names=["x", "y"]),
        ClusteringTable({"cluster2": [1, 2]}),
        SeqClaraResult({"a": 1}),
        ClustrangeFamilyResult({"a": 1}),
    ]
    for original in cases:
        duplicate = original.copy()
        assert type(duplicate) is type(original)
        for attribute in ("r_class", "row_names", "column_names"):
            if hasattr(original, attribute):
                assert getattr(duplicate, attribute) == getattr(original, attribute)


def test_l41_copies_do_not_share_columns_or_additions():
    result = ClustassocResult(
        {"Unaccounted": [1.0], "Remaining": [2.0], "BIC": [3.0], "numcluster": [1]},
        row_names=["No Clustering"],
        additions={"BICgain": [0.5]},
    )
    duplicate = result.copy()
    duplicate["BIC"][0] = -999.0
    duplicate.additions["BICgain"][0] = -777.0
    assert result["BIC"][0] == 3.0
    assert result.additions["BICgain"][0] == 0.5
    for cls in (BootClustrangeResult, SeqNullCQIResult):
        original = cls({"kvals": [2, 3]}, additions={"samples": [np.array([0, 1])]})
        copied = original.copy()
        copied["kvals"].append(4)
        copied.additions["samples"][0][0] = 9
        assert original["kvals"] == [2, 3]
        assert int(original.additions["samples"][0][0]) == 0
        assert copied.r_class == original.r_class


def test_l41_clustassoc_result_does_not_alias_the_callers_lists():
    values = {"Unaccounted": [1.0], "Remaining": [2.0], "BIC": [3.0], "numcluster": [1]}
    result = ClustassocResult(values, row_names=["No Clustering"])
    values["BIC"][0] = 123.0
    assert result["BIC"][0] == 3.0


# --------------------------------------------------------------------------- L42


def test_l42_large_integers_are_exact_and_never_overflow():
    assert validate_integer_control(10**39, name="R") == 10**39
    assert validate_integer_control(10**400, name="R") == 10**400
    assert validate_integer_control(np.int64(7), name="R") == 7
    assert validate_integer_control(2.0**53, name="R") == 2**53


@pytest.mark.parametrize("value", [1e300, 2.0**53 + 2.0, -1e20, float("inf"), float("nan"), 2.5])
def test_l42_floats_that_are_not_exact_integers_are_refused(value):
    with pytest.raises(ValueError, match="R must be an integer"):
        validate_integer_control(value, name="R")


# --------------------------------------------------------------------------- L44


def _verifier_case(tmp_path: Path, monkeypatch):
    from .test_traminex_compatibility import (
        _commitment,
        _compatibility_module,
        _configure,
        _package,
    )

    compatibility = _compatibility_module()
    root = _package(tmp_path)
    commitment = _commitment(root)
    _configure(monkeypatch, compatibility, root, commitment)
    return compatibility, root


@pytest.mark.parametrize(
    "relative", ["orphan.pyc", "native.so", "sub/extension.cpython-312-x86_64-linux-gnu.so"]
)
def test_l44_importable_code_outside_the_commitment_is_refused(tmp_path, monkeypatch, relative):
    compatibility, root = _verifier_case(tmp_path, monkeypatch)
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"not covered by the commitment")
    with pytest.raises(
        compatibility.TraminexCompatibilityError,
        match="importable code the commitment does not cover",
    ):
        compatibility.verify_traminex_compatibility()


_PB_KERNELS = "_pb_kernels" + importlib.machinery.EXTENSION_SUFFIXES[0]


def test_l44_traminex_own_native_accelerator_at_the_root_is_accepted(tmp_path, monkeypatch):
    # traminex installs its optional pybind11 module traminex._pb_kernels into the
    # package root (its CMakeLists.txt); the published compiled traminex-0.2.3 wheel
    # carries traminex/_pb_kernels.cpython-312-x86_64-linux-gnu.so. The L44 repair
    # refused it; verification on 2026-11-23 found that regression.
    compatibility, root = _verifier_case(tmp_path, monkeypatch)
    (root / _PB_KERNELS).write_bytes(b"platform build, not content-pinned")
    compatibility.verify_traminex_compatibility()
    assert compatibility._VERIFIED is True


@pytest.mark.parametrize(
    "relative",
    [
        "sub/" + _PB_KERNELS,  # the accelerator's name outside the package root
        "_pb_kernels.pyc",  # sourceless bytecode under that name
        "_pb_kernels_extra" + importlib.machinery.EXTENSION_SUFFIXES[0],  # another module
    ],
)
def test_l44_only_the_accelerator_name_at_the_root_is_exempt(tmp_path, monkeypatch, relative):
    compatibility, root = _verifier_case(tmp_path, monkeypatch)
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"not covered by the commitment")
    with pytest.raises(
        compatibility.TraminexCompatibilityError,
        match="importable code the commitment does not cover",
    ):
        compatibility.verify_traminex_compatibility()


def test_l44_caches_type_marker_and_metadata_stay_outside_the_check(tmp_path, monkeypatch):
    compatibility, root = _verifier_case(tmp_path, monkeypatch)
    cache = root / "__pycache__"
    cache.mkdir()
    (cache / "provider.cpython-312.pyc").write_bytes(b"compiled-cache")
    (root / "py.typed").write_text("", encoding="utf-8")
    metadata = root / "traminex-0.0.8.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Version: different text\n", encoding="utf-8")
    compatibility.verify_traminex_compatibility()
    assert compatibility._VERIFIED is True
