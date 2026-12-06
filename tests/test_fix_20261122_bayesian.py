"""Regressions for the 2026-11-22 integrated audit, slice C (Bayesian RARCAT).

These are software repairs under docs/maintainers/SCIENTIFIC_GOVERNANCE.md:
numerical guards, bookkeeping and reporting. No prior, feasibility envelope,
threshold or calibration qualification changes, and no governed study is rerun.

H3  -- a categorical predictor given as strings, pandas ``string`` or object
       integers keeps its full level set in per-level counterfactual frames.
M21 -- B4 re-checks B3's zero-sum identity with B3's scale-aware tolerance.
M22 -- duplicate coefficient names are refused before sampling.
M23 -- credible-interval endpoints follow exact cumulative-weight arithmetic.
M24 -- the dominated-mass warning states only what the mass supports.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from weightedcluster import _bayesian_rarcat_conditional as b3
from weightedcluster import _bayesian_rarcat_mixture as b4
from weightedcluster import _bayesian_rarcat_partition as b2


def _partition(n: int = 8, K: int = 2, B: int = 32, seed: int = 4):
    pos = np.concatenate([np.linspace(0, 1, n // 2), np.linspace(10, 11, n - n // 2)])
    ids = list(range(100, 100 + n))
    if K == 3:
        labels = [10] * (n // 3) + [20] * (n // 3) + [30] * (n - 2 * (n // 3))
    else:
        labels = [10] * (n // 2) + [20] * (n - n // 2)
    return b2.build_partition_posterior(
        dissimilarity=np.abs(pos[:, None] - pos[None, :]),
        reference_labels=labels,
        observation_ids=ids,
        reference_observation_ids=ids,
        B=B,
        npass=3,
        root_seed=seed,
    )


def _design(partition, extra, formula, continuous, steps=None):
    columns = {
        "cluster": pd.Categorical(
            partition.reference_labels,
            categories=partition.reference_cluster_order,
            ordered=True,
        )
    }
    columns.update(extra)
    frame = pd.DataFrame(columns, index=partition.observation_ids)
    return b3.prepare_conditional_design(
        partition_posterior=partition,
        formula=formula,
        data=frame,
        continuous_predictors=continuous,
        counterfactual_steps={} if steps is None else steps,
    )


# --------------------------------------------------------------------------- H3

X8 = np.array([2.0, 5.0, 3.5, 9.0, 7.0, 4.0, 11.0, 8.0])
G8 = list("abcabcab")


@pytest.mark.parametrize(
    "factor",
    [
        np.array(G8, dtype=object),
        pd.array(G8, dtype="string"),
    ],
    ids=["object-strings", "pandas-string"],
)
def test_h3_string_factor_effects_equal_the_categorical_control(factor):
    partition = _partition()
    control = _design(partition, {"x": X8, "g": pd.Categorical(G8)}, "cluster ~ x + g", ("x",))
    design = _design(partition, {"x": X8, "g": factor}, "cluster ~ x + g", ("x",))
    assert design.factor_levels == control.factor_levels
    beta = np.zeros((1, 2, len(design.coefficient_coordinates), 2))
    beta[..., 1] = np.random.default_rng(0).normal(size=beta[..., 1].shape)
    expected = b3.compute_drawwise_effects(
        prepared=control, beta_full=beta, component_identifier="c"
    )
    observed = b3.compute_drawwise_effects(
        prepared=design, beta_full=beta, component_identifier="c"
    )
    assert [e.metadata.effect_identifier for e in observed] == [
        e.metadata.effect_identifier for e in expected
    ]
    for left, right in zip(observed, expected, strict=True):
        np.testing.assert_array_equal(left.observation_effects, right.observation_effects)
        np.testing.assert_array_equal(left.ame_draws, right.ame_draws)


def test_h3_object_integer_factor_keeps_every_level():
    partition = _partition()
    codes = np.array([1, 2, 3, 1, 2, 3, 1, 2], dtype=object)
    control = _design(
        partition,
        {"x": X8, "g": pd.Categorical([1, 2, 3, 1, 2, 3, 1, 2])},
        "cluster ~ x + g",
        ("x",),
    )
    design = _design(partition, {"x": X8, "g": codes}, "cluster ~ x + g", ("x",))
    beta = np.zeros((1, 2, len(design.coefficient_coordinates), 2))
    beta[..., 1] = np.random.default_rng(1).normal(size=beta[..., 1].shape)
    observed = b3.compute_drawwise_effects(
        prepared=design, beta_full=beta, component_identifier="c"
    )
    expected = b3.compute_drawwise_effects(
        prepared=control, beta_full=beta, component_identifier="c"
    )
    for left, right in zip(observed, expected, strict=True):
        np.testing.assert_array_equal(left.ame_draws, right.ame_draws)


def _public_inputs(factor):
    coordinates = np.asarray([-4.2, -4.0, -3.8, -3.6, 3.6, 3.8, 4.0, 4.2])
    ids = tuple(f"fix-h3-{index:02d}" for index in range(8))
    frame = pd.DataFrame(
        {
            "cluster": pd.Categorical(
                ("north",) * 4 + ("south",) * 4, categories=("north", "south"), ordered=True
            ),
            "x": np.asarray([-2.1, -1.4, -0.8, -0.3, 0.3, 0.8, 1.4, 2.1]),
            "g": factor,
        },
        index=pd.Index(ids, name="case_id"),
    )
    controls = {
        "formula": "cluster ~ 1 + x + g",
        "data": frame,
        "B": 8,
        "npass": 5,
        "partition_root_seed": 510201,
        "conditional_root_seed": 510202,
        "continuous_predictors": ("x",),
        "counterfactual_steps": {},
    }
    return np.abs(coordinates[:, None] - coordinates[None, :]), controls


G_PUBLIC = ["a", "b", "b", "a", "a", "b", "a", "b"]


@pytest.fixture(scope="module")
def h3_public_pair():
    from weightedcluster import bayes_rarcat

    dissimilarity, control = _public_inputs(pd.Categorical(G_PUBLIC, categories=["a", "b"]))
    _, strings = _public_inputs(np.asarray(G_PUBLIC, dtype=object))
    return bayes_rarcat(dissimilarity, **control), bayes_rarcat(dissimilarity, **strings)


@pytest.mark.qualified_bayesian
def test_h3_public_string_factor_equals_the_categorical_control(h3_public_pair):
    control, strings = h3_public_pair
    assert control.status == strings.status
    assert strings.failures == control.failures
    assert [s.descriptor.target_identifier for s in strings.coefficient_summaries] == [
        s.descriptor.target_identifier for s in control.coefficient_summaries
    ]
    for left, right in zip(
        (*strings.coefficient_summaries, *strings.effect_summaries),
        (*control.coefficient_summaries, *control.effect_summaries),
        strict=True,
    ):
        assert left.posterior_mean == right.posterior_mean
        assert left.interval_94 == right.interval_94


@pytest.mark.qualified_bayesian
def test_h3_post_sampling_design_failure_names_its_stage(monkeypatch):
    from weightedcluster import bayes_rarcat

    def broken(**kwargs):
        raise RuntimeError("injected counterfactual design failure")

    monkeypatch.setattr(b3, "compute_drawwise_effects", broken)
    dissimilarity, control = _public_inputs(pd.Categorical(G_PUBLIC, categories=["a", "b"]))
    result = bayes_rarcat(dissimilarity, **control)
    assert result.status == "blocked"
    reasons = {reason for component in result.failures for reason in component.failure_reasons}
    assert "effect_computation_exception" in reasons
    assert "sampling_exception" not in reasons


# --------------------------------------------------------------------------- M21


@pytest.mark.parametrize("scale", [1.0, 1e-5, 1e-6])
def test_m21_b4_accepts_valid_small_unit_b3_effects(scale):
    partition = _partition(n=9, K=3)
    x0 = np.array([-2.0, -1.0, -0.5, 0.3, 0.2, 1.0, 1.5, 2.0, 0.7])
    design = _design(partition, {"x": x0 * scale}, "cluster ~ x", ("x",))
    beta = np.zeros((4, 500, 2, 3))
    beta[..., 1:] = np.random.default_rng(3).normal(size=beta[..., 1:].shape)
    effect = b3.compute_drawwise_effects(prepared=design, beta_full=beta, component_identifier="c")[
        0
    ]
    b4._validate_b3_effect_zero_sum(
        design, effect.metadata, effect.observation_effects, effect.ame_draws
    )


def test_m21_b4_still_refuses_a_violated_zero_sum_array():
    partition = _partition(n=9, K=3)
    x0 = np.array([-2.0, -1.0, -0.5, 0.3, 0.2, 1.0, 1.5, 2.0, 0.7])
    design = _design(partition, {"x": x0 * 1e-5}, "cluster ~ x", ("x",))
    beta = np.zeros((4, 500, 2, 3))
    beta[..., 1:] = np.random.default_rng(3).normal(size=beta[..., 1:].shape)
    effect = b3.compute_drawwise_effects(prepared=design, beta_full=beta, component_identifier="c")[
        0
    ]
    broken = np.array(effect.observation_effects, copy=True)
    broken[..., 0] += 1e-3 * np.max(np.abs(broken))
    with pytest.raises(ValueError, match="zero-sum"):
        b4._validate_b3_effect_zero_sum(design, effect.metadata, broken, effect.ame_draws)


# --------------------------------------------------------------------------- M22


def test_m22_coefficient_name_collision_is_refused_before_sampling():
    partition = _partition()
    with pytest.raises(ValueError, match="coefficient name"):
        _design(
            partition,
            {"x": X8, "g": pd.Categorical(list("abababab")), "gb": X8[::-1]},
            "cluster ~ g + gb",
            ("gb",),
        )


# --------------------------------------------------------------------------- M23


def _exact_quantile(values, weights, q):
    order = np.argsort(values, kind="stable")
    total = sum(Fraction(float(w)) for w in weights)
    threshold = Fraction(float(q)) * total
    running = Fraction(0)
    for index in order:
        running += Fraction(float(weights[index]))
        if running >= threshold:
            return float(values[index])
    return float(values[order[-1]])


@pytest.mark.parametrize("draws", [10, 2000])
def test_m23_two_component_endpoint_matches_exact_arithmetic(draws):
    values = np.concatenate([np.linspace(-0.001, 0.001, draws), np.linspace(9.999, 10.001, draws)])
    weights = np.concatenate([np.full(draws, 0.97 / draws), np.full(draws, 0.03 / draws)])
    for q in (0.03, 0.97):
        assert b4.weighted_empirical_quantile(values, weights, q) == _exact_quantile(
            values, weights, q
        )
    assert b4.weighted_empirical_quantile(values, weights, 0.97) == 0.001


def test_m23_three_component_lower_endpoint_matches_exact_arithmetic():
    draws = 2000
    values = np.concatenate([np.linspace(c - 0.001, c + 0.001, draws) for c in (0.0, 10.0, 20.0)])
    weights = np.concatenate([np.full(draws, m / draws) for m in (0.01, 0.02, 0.97)])
    observed = b4.weighted_empirical_quantile(values, weights, 0.03)
    assert observed == _exact_quantile(values, weights, 0.03)
    assert math.isclose(observed, 10.001)


# --------------------------------------------------------------------------- M24


def test_m24_dominated_mass_warning_does_not_claim_negligible_variance():
    text = " ".join(b2._dominated_mass_warning(0.96))
    assert "negligible" not in text
    assert "close to conditional" not in text
    assert "0.96" in text
    assert "does not bound" in text


# --------------------------------------------------------------------------- M25


@pytest.mark.qualified_bayesian
def test_m25_unlabelled_distance_rows_cannot_be_checked_against_the_data(monkeypatch):
    """Boundary: an unlabelled matrix carries no row identity (caller's obligation).

    The facade hands B2 the data frame's index as both identity vectors, so a
    frame reordered against an unchanged matrix is accepted; the vignette says
    the caller must align the rows. No labelled-distance API is added here.
    """
    from weightedcluster import bayes_rarcat

    seen = []
    real_b2 = b2.build_partition_posterior

    def observing_b2(**kwargs):
        seen.append((list(kwargs["observation_ids"]), list(kwargs["reference_observation_ids"])))
        return real_b2(**kwargs)

    class _StopAfterB2(Exception):
        pass

    def stop(**kwargs):
        raise _StopAfterB2

    monkeypatch.setattr(b2, "build_partition_posterior", observing_b2)
    monkeypatch.setattr(b3, "fit_conditional_posteriors", stop)
    dissimilarity, controls = _public_inputs(pd.Categorical(G_PUBLIC, categories=["a", "b"]))
    reordered = dict(controls)
    # Swap two rows of one cluster: the response order is unchanged, the matrix is not.
    reordered["data"] = controls["data"].iloc[[1, 0, 2, 3, 4, 5, 6, 7]]
    for arguments in (controls, reordered):
        with pytest.raises(_StopAfterB2):
            bayes_rarcat(dissimilarity, **arguments)
    assert seen[0][0] == seen[0][1] == list(controls["data"].index)
    assert seen[1][0] == seen[1][1] == list(reordered["data"].index)


# --------------------------------------------------------------------------- L46


def test_l46_design_accepts_a_varying_predictor_in_small_units():
    partition = _partition()
    for scale in (1.0, 2.0**-70, 2.0**70):
        design = _design(partition, {"x": X8 * scale}, "cluster ~ x", ("x",))
        assert design.continuous_predictors == ("x",)
    with pytest.raises(ValueError, match="constant continuous predictor"):
        _design(partition, {"x": np.full(8, 3.0)}, "cluster ~ x", ("x",))


@pytest.mark.qualified_bayesian
def test_l46_diagnostics_do_not_depend_on_predictor_units():
    draws = np.random.default_rng(777).normal(0.03, 0.01, size=(4, 500))
    reference = b3.summarize_target_draws(draws, target_identifier="t")
    for scale in (2.0**-70, 2.0**70):
        scaled = b3.summarize_target_draws(draws * scale, target_identifier="t")
        assert scaled.rhat == pytest.approx(reference.rhat, rel=1e-12)
        assert scaled.bulk_ess == pytest.approx(reference.bulk_ess, rel=1e-9)
        assert scaled.growth.status == reference.growth.status
        assert scaled.growth.mean_change_in_sd == pytest.approx(
            reference.growth.mean_change_in_sd, rel=1e-12
        )
    constant = b3.summarize_target_draws(np.full((4, 500), 0.25), target_identifier="c")
    assert np.isnan(constant.rhat)
    assert constant.growth.failure_reasons == ("constant_nonstructural",)


# --------------------------------------------------------------------------- L47


def test_l47_string_true_false_levels_are_named_like_r_model_matrix(r_parity_session):
    partition = _partition()
    levels = ["False", "True", "True", "False", "True", "False", "False", "True"]
    expected = list(
        r_parity_session.r(
            "colnames(model.matrix(~ x + g, data.frame(x=1:8, g=c("
            + ",".join(f"'{v}'" for v in levels)
            + "))))"
        )
    )
    design = _design(
        partition, {"x": X8, "g": np.asarray(levels, dtype=object)}, "cluster ~ x + g", ("x",)
    )
    assert list(design.coefficient_coordinates) == expected == ["(Intercept)", "x", "gTrue"]
    flags = [value == "True" for value in levels]
    expected_logical = list(
        r_parity_session.r(
            "colnames(model.matrix(~ x + g, data.frame(x=1:8, g=c("
            + ",".join("TRUE" if f else "FALSE" for f in flags)
            + "))))"
        )
    )
    logical = _design(partition, {"x": X8, "g": np.asarray(flags)}, "cluster ~ x + g", ("x",))
    assert (
        list(logical.coefficient_coordinates) == expected_logical == ["(Intercept)", "x", "gTRUE"]
    )


def test_l47_levels_rendering_to_one_name_are_distinct_or_refused():
    partition = _partition()
    levels = ["a", "TRUE", "True", "a", "TRUE", "True", "a", "TRUE"]
    design = _design(partition, {"g": np.asarray(levels, dtype=object)}, "cluster ~ g", ())
    names = list(design.coefficient_coordinates)
    assert len(names) == len(set(names))


# --------------------------------------------------------------------------- L48-L55 (storage, bookkeeping)

import dataclasses  # noqa: E402
import importlib.util  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from weightedcluster import _bayesian_rarcat_storage as storage  # noqa: E402

_FIXTURE_NAME = "_b4_mixture_test_fixtures"
if _FIXTURE_NAME not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        _FIXTURE_NAME, Path(__file__).with_name("test_bayesian_rarcat_b4_mixture.py")
    )
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_FIXTURE_NAME] = _module
    _spec.loader.exec_module(_module)
phase_pair = sys.modules[_FIXTURE_NAME].phase_pair


def _fit_with_index(index: pd.Index):
    positions = np.asarray([0.0, 0.5, 1.0, 3.0, 3.5, 4.0])
    ids = list(index)
    partition = b2.build_partition_posterior(
        dissimilarity=np.abs(positions[:, None] - positions[None, :]),
        reference_labels=[10, 10, 10, 20, 20, 20],
        observation_ids=ids,
        reference_observation_ids=ids,
        B=8,
        npass=3,
        root_seed=4,
    )
    frame = pd.DataFrame(
        {
            "cluster": pd.Categorical(
                partition.reference_labels,
                categories=partition.reference_cluster_order,
                ordered=True,
            ),
            "x": [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0],
        },
        index=index,
    )
    conditional = b3.fit_conditional_posteriors(
        partition_posterior=partition,
        formula="cluster ~ x",
        data=frame,
        continuous_predictors=("x",),
        counterfactual_steps={},
        root_seed=11,
    )
    return b4.integrate_conditional_posteriors(partition, conditional)


@pytest.mark.qualified_bayesian
def test_l48_writer_refuses_mixed_identifiers_before_writing_anything(tmp_path):
    result = _fit_with_index(pd.Index([1, "b", 3, "d", 5, "f"], dtype=object))
    assert result.status == "pass"
    with pytest.raises(ValueError, match="all integers or all strings"):
        storage.write_bayes_rarcat_result(result, tmp_path / "bundle")
    assert sorted(path.name for path in tmp_path.iterdir()) == []


@pytest.mark.qualified_bayesian
def test_l48_writer_refuses_a_pandas_string_index_and_removes_its_temporary(tmp_path):
    result = _fit_with_index(pd.Index(list("abcdef"), dtype="string"))
    assert result.status == "pass"
    with pytest.raises(ValueError, match="cannot serialize a pandas string index"):
        storage.write_bayes_rarcat_result(result, tmp_path / "bundle")
    assert sorted(path.name for path in tmp_path.iterdir()) == []


def test_l48_failed_write_removes_only_its_own_temporary(phase_pair, tmp_path, monkeypatch):
    result = b4.integrate_conditional_posteriors(*phase_pair)
    unrelated = tmp_path / ".bundle.tmp-unrelated"
    unrelated.mkdir()

    def fail_validation(path):
        raise ValueError("forced validation failure")

    monkeypatch.setattr(storage, "_validate_written_bundle", fail_validation)
    with pytest.raises(ValueError, match="forced"):
        storage.write_bayes_rarcat_result(result, tmp_path / "bundle")
    assert sorted(path.name for path in tmp_path.iterdir()) == [unrelated.name]


def test_l49_every_result_array_is_read_only_and_edits_are_refused(phase_pair):
    result = b4.integrate_conditional_posteriors(*phase_pair)
    writable = []
    seen = set()

    def visit(value, label):
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, np.ndarray):
            if value.flags.writeable:
                writable.append(label)
        elif dataclasses.is_dataclass(value) and not isinstance(value, type):
            for field in dataclasses.fields(value):
                visit(getattr(value, field.name), f"{label}.{field.name}")
        elif isinstance(value, (tuple, list)):
            for index, item in enumerate(value):
                visit(item, f"{label}[{index}]")

    visit(result, "result")
    assert writable == []
    diagnostic = result.partition_posterior.alignment_diagnostics[0]
    original = diagnostic.weighted_overlap.copy()
    try:
        diagnostic.weighted_overlap.setflags(write=True)
        with pytest.raises(ValueError, match="alignment diagnostic 0"):
            b4.validate_bayes_rarcat_result(result)  # writable array refused
        diagnostic.weighted_overlap[...] = 0.0
        diagnostic.weighted_overlap.setflags(write=False)
        with pytest.raises(ValueError, match="alignment diagnostic 0"):
            b4.validate_bayes_rarcat_result(result)  # edited, re-locked array refused
    finally:
        # The fixture is shared by the module: put the record back as it was.
        diagnostic.weighted_overlap.setflags(write=True)
        diagnostic.weighted_overlap[...] = original
        diagnostic.weighted_overlap.setflags(write=False)
    b4.validate_bayes_rarcat_result(result)


def test_l50_an_unweighted_tie_break_is_not_a_weighting_difference():
    tie = b2.align_partition(
        [1, 2, 1, 2], ["a", "a", "b", "b"], weights=np.array([0.5, 2.0, 1.0, 0.5])
    )
    assert tie.unweighted_ambiguous
    assert tie.weighted_mapping != tie.unweighted_mapping
    assert tie.weighted_vs_unweighted_different is False
    # Control: an unambiguous unweighted mapping that genuinely differs is counted.
    real = b2.align_partition(
        [1, 1, 1, 2, 2, 2, 2],
        ["a", "a", "b", "b", "b", "a", "a"],
        weights=np.array([5.0, 5.0, 0.1, 0.1, 0.1, 0.1, 0.1]),
    )
    assert real.weighted_vs_unweighted_different == (
        real.weighted_mapping != real.unweighted_mapping
    )


def test_l51_only_the_root_manifest_is_outside_the_inventory(tmp_path):
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    assert storage._inventory(tmp_path) == []
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "manifest.json").write_text("{}", encoding="utf-8")
    # A nested file of that name is now a payload and, being unexpected, is refused
    # instead of silently skipped.
    with pytest.raises(ValueError, match="nested/manifest.json"):
        storage._inventory(tmp_path)


@pytest.mark.qualified_bayesian
def test_l52_published_root_follows_the_umask(phase_pair, tmp_path):
    result = b4.integrate_conditional_posteriors(*phase_pair)
    previous = os.umask(0o022)
    try:
        bundle = storage.write_bayes_rarcat_result(result, tmp_path / "bundle")
    finally:
        os.umask(previous)
    assert (bundle.stat().st_mode & 0o777) == 0o755


def test_l53_interaction_only_factor_formula_is_refused_with_its_reason():
    partition = _partition()
    g = pd.Categorical(list("pqpqpqpq"))
    h = pd.Categorical(list("uuvvuuvv"))
    with pytest.raises(ValueError, match="rank-deficient indicator"):
        _design(partition, {"g": g, "h": h}, "cluster ~ 1 + g:h", ())
    nested = _design(partition, {"g": g, "h": h}, "cluster ~ g + g:h", ())
    assert nested.coefficient_coordinates == ("(Intercept)", "gq", "gp:hv", "gq:hv")


def test_l54_empty_numpy_string_round_trips_through_the_scalar_codec():
    for value in (np.str_(""), np.str_("a\x00b"), np.str_("x")):
        decoded = storage._decode_scalar(storage._encode_scalar(value))
        assert type(decoded) is np.str_ and decoded == value


@pytest.mark.qualified_bayesian
def test_l55_prior_predictive_block_prints_its_failure():
    from weightedcluster import bayes_rarcat

    positions = np.concatenate([np.linspace(0, 1, 4), np.linspace(10, 11, 4)])
    frame = pd.DataFrame(
        {
            "cluster": pd.Categorical([10] * 4 + [20] * 4, categories=[10, 20], ordered=True),
            "x": np.array([-2.0, -1.0, -0.5, 0.3, 0.2, 1.0, 1.5, 2.0]),
        },
        index=list(range(100, 108)),
    )
    prior = {
        "mean": np.zeros((2, 1)),
        "sigma": np.full((2, 1), 1e308),
        "coefficient_coordinates": ("(Intercept)", "x"),
        "nonreference_cluster_coordinates": (20,),
    }
    result = bayes_rarcat(
        np.abs(positions[:, None] - positions[None, :]),
        formula="cluster ~ x",
        data=frame,
        B=32,
        npass=3,
        partition_root_seed=1,
        conditional_root_seed=2,
        continuous_predictors=("x",),
        counterfactual_steps={},
        user_prior=prior,
    )
    assert result.conditional_posterior.prior_predictive.status != "pass"
    text = b4.format_bayes_rarcat_result(result)
    assert "failures: 0" not in text
    reasons = result.conditional_posterior.prior_predictive.failure_reasons
    assert "prior predictive:" in text and all(reason in text for reason in reasons)


@pytest.mark.parametrize(
    "formula, expected",
    [
        ("cluster ~ 0 + g + h", ("gp", "gq", "hv")),
        ("cluster ~ 0 + h + g", ("hu", "hv", "gq")),
        ("cluster ~ 0 + g + h + g:h", ("gp", "gq", "hv", "gq:hv")),
    ],
)
def test_review_r1_2_no_intercept_factor_designs_are_kept_like_r(
    r_parity_session, formula, expected
):
    """Review R1-2: without an intercept the first factor absorbs it, as in R and patsy."""
    partition = _partition()
    g = pd.Categorical(list("pqpqpqpq"))
    h = pd.Categorical(list("uuvvuuvv"))
    rhs = formula.split("~", 1)[1].strip()
    r_names = [
        str(v)
        for v in r_parity_session.r(
            "colnames(model.matrix(~ "
            + rhs
            + ", data.frame(g=factor(c('p','q','p','q','p','q','p','q')), "
            "h=factor(c('u','u','v','v','u','u','v','v')))))"
        )
    ]
    assert tuple(r_names) == expected
    design = _design(partition, {"g": g, "h": h}, formula, ())
    assert design.coefficient_coordinates == expected


@pytest.mark.parametrize("route", ["deepcopy", "pickle"])
def test_review_r1_5_copied_partition_results_stay_valid(route):
    """Review R1-5: a copied or unpickled B2 result kept writable alignment arrays."""
    import copy
    import pickle

    partition = _partition()
    b4._validate_b2(partition)
    duplicate = (
        copy.deepcopy(partition) if route == "deepcopy" else pickle.loads(pickle.dumps(partition))
    )
    b4._validate_b2(duplicate)
    for diagnostic in duplicate.alignment_diagnostics:
        for name in ("aligned", "weighted_overlap", "unweighted_overlap"):
            assert not getattr(diagnostic, name).flags.writeable


@pytest.mark.qualified_bayesian
def test_review_r1_6_temporary_bundle_stays_private_until_publication(
    phase_pair, tmp_path, monkeypatch
):
    """Review R1-6: the umask permission was applied before the contents were written."""
    result = b4.integrate_conditional_posteriors(*phase_pair)
    modes = []
    original = storage._manifest

    def recording(result_object, root):
        modes.append(os.stat(root).st_mode & 0o777)
        return original(result_object, root)

    monkeypatch.setattr(storage, "_manifest", recording)
    previous = os.umask(0o022)
    try:
        bundle = storage.write_bayes_rarcat_result(result, tmp_path / "bundle")
    finally:
        os.umask(previous)
    assert modes == [0o700]
    assert os.stat(bundle).st_mode & 0o777 == 0o755
