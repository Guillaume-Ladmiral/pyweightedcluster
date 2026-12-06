"""Regressions for the 2026-11-22 integrated audit, slice J (documentation, tooling, CI).

M28 / GAP-7 -- the parity comparators match non-finite values exactly and fail on a
               statistic missing on both sides.
L57 -- the Ward benchmark states the nearest-neighbour-chain complexity.
L59 -- the comparison tutorial loops test the stored key ``ward.D2``.
L62 -- the architecture module map lists every package module.
L63 -- the CI backend matrix runs the full suite under the pure and Numba tiers.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
INF = float("inf")
NAN = float("nan")


def _phase0_script():
    spec = importlib.util.spec_from_file_location(
        "run_r_parity_phase0_under_test", REPO_ROOT / "scripts" / "run_r_parity_phase0.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- M28 / GAP-7


@pytest.mark.parametrize(
    "left, right, expected",
    [
        (1.0, 1.5, 0.5),
        (NAN, NAN, 0.0),
        (INF, INF, 0.0),
        (-INF, -INF, 0.0),
        (INF, -INF, INF),
        (NAN, 1.0, INF),
        (1.0, NAN, INF),
        (INF, 1.0, INF),
        (NAN, INF, INF),
    ],
)
def test_m28_script_absdiff_matches_non_finite_values_exactly(left, right, expected):
    assert _phase0_script()._absdiff(left, right) == expected


def test_m28_script_array_and_statistic_differences():
    script = _phase0_script()
    assert script._max_absdiff([1.0, NAN], [1.0, NAN]) == 0.0
    assert script._max_absdiff([1.0, NAN], [1.0, 2.0]) == INF
    assert script._max_absdiff([1.0, 2.0], [1.0, 2.5]) == 0.5
    assert script._max_absdiff([1.0], [1.0, 2.0]) == INF
    assert script._stat_absdiff({"ASW": 0.5}, {"ASW": 0.25}, "ASW") == 0.25
    assert script._stat_absdiff({}, {"ASW": 0.25}, "ASW") == INF
    assert script._stat_absdiff({}, {}, "ASW") == INF  # missing on both sides fails


@pytest.mark.parametrize(
    "left, right, expected",
    [
        (1.0, 1.0 + 1e-12, True),
        (NAN, NAN, True),
        (INF, INF, True),
        (INF, -INF, False),
        (NAN, 0.0, False),
        (0.0, NAN, False),
        (INF, 1e308, False),
    ],
)
def test_m28_parity_values_match_is_exact_for_non_finite_values(left, right, expected):
    from .r_parity_utils import parity_values_match

    assert parity_values_match(left, right, atol=1e-6, rtol=1e-5) is expected


@pytest.mark.parametrize("module_name", ["test_r_parity_cmpcluster", "test_r_parity_phase0"])
@pytest.mark.parametrize("left, right", [(INF, -INF), (NAN, 1.0), (1.0, NAN), (INF, NAN)])
def test_m28_check_close_rejects_mismatched_non_finite_values(module_name, left, right):
    module = importlib.import_module(f"tests.{module_name}")
    with pytest.raises(pytest.fail.Exception):
        module._check_close(left, right, metric="probe")
    module._check_close(left, left, metric="same value passes")


def test_m28_phase0_required_statistic_missing_fails():
    module = importlib.import_module("tests.test_r_parity_phase0")
    assert module._required({"ASW": 0.5}, "ASW") == 0.5
    with pytest.raises(pytest.fail.Exception, match="missing"):
        module._required({}, "ASW")


# --------------------------------------------------------------------------- L57 / L59


def test_l57_ward_benchmark_states_the_nearest_neighbour_chain_cost():
    text = (REPO_ROOT / "benchmarks" / "bench_linkage.py").read_text(encoding="utf-8")
    assert "O(N^3) time" not in text
    assert "O(N^2) time" in text
    tutorial = (REPO_ROOT / "docs" / "vignettes" / "wccmpcluster_tutorial.qmd").read_text(
        encoding="utf-8"
    )
    assert "Exact Ward is still an O(N³)" not in tutorial
    assert "| Ward (exact `ward.D2`) | O(N³)" not in tutorial


def test_l59_tutorial_loops_use_the_stored_ward_key():
    tutorial = (REPO_ROOT / "docs" / "vignettes" / "wccmpcluster_tutorial.qmd").read_text(
        encoding="utf-8"
    )
    assert 'for method in ["pam", "average", "complete", "ward"]:' not in tutorial
    assert 'for method in ["pam", "average", "ward", "diana"]:' not in tutorial
    assert '"\\\\n' not in tutorial  # no literal backslash-n in printed headings (L60)


# --------------------------------------------------------------------------- L62 / L63


def test_l62_architecture_module_map_lists_every_package_module():
    text = (REPO_ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    package = REPO_ROOT / "src" / "weightedcluster"
    modules = sorted(path.name for path in package.glob("*.py"))
    missing = [name for name in modules if f"`{name}`" not in text]
    assert missing == []


@pytest.mark.skipif(
    not (REPO_ROOT / ".github" / "workflows" / "ci.yml").is_file(),
    reason="needs .github/workflows/ci.yml, which the published package leaves out",
)
def test_l63_ci_matrix_keeps_the_selected_backend_for_the_full_suite():
    import yaml

    workflow = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text())
    assert isinstance(workflow, dict) and "jobs" in workflow
    text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "verified restored full-suite backend dependencies" not in text
    assert "restore_backend_dependencies\n          trap - EXIT" not in text
