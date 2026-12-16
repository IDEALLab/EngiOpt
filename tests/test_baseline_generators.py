"""Tests for the two fitted baselines: nearest-neighbor retrieval and ridge regression."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, TYPE_CHECKING

import numpy as np
import torch as th

from engiopt.core import ConditionBatch
from engiopt.evaluation.evaluator import _parameter_count
from engiopt.generators.knn_retrieval.adapter import KNNRetrieval
from engiopt.generators.knn_retrieval.adapter import match_volume_fraction
from engiopt.generators.linear_regression.adapter import LinearRegression
from engiopt.generators.linear_regression.linear_regression import polynomial_features

if TYPE_CHECKING:
    from pathlib import Path

KEYS = ("volfrac", "rmin")
SHAPE = (8, 10)

# Three training briefs, each with its own design: a constant field at the brief's volume.
TRAIN_CONDITIONS = np.array([[0.2, 1.0], [0.4, 2.0], [0.6, 3.0]])
TRAIN_DESIGNS = np.stack([np.full(SHAPE, v, dtype=np.float32) for v in (0.2, 0.4, 0.6)])


def _batch(rows: list[list[float]]) -> ConditionBatch:
    return ConditionBatch(tensor=th.tensor(rows, dtype=th.float64), keys=KEYS)


def _knn(problem: Any, *, k: int = 1, match_volume: bool = False) -> KNNRetrieval:
    return KNNRetrieval(
        conditions=TRAIN_CONDITIONS,
        designs=TRAIN_DESIGNS,
        scale=TRAIN_CONDITIONS.std(axis=0),
        k=k,
        match_volume=match_volume,
        problem=problem,
        problem_id="fake",
        seed=1,
        device=th.device("cpu"),
        condition_keys=KEYS,
    )


def test_knn_returns_the_nearest_training_design_untouched(fake_problem: Any) -> None:
    """With k=1 and no volume matching, the output is a training design, unblended."""
    designs = _knn(fake_problem)._sample(_batch([[0.41, 2.1], [0.58, 2.9]]), n=2)
    np.testing.assert_array_equal(designs[0], TRAIN_DESIGNS[1])
    np.testing.assert_array_equal(designs[1], TRAIN_DESIGNS[2])


def test_knn_is_the_same_for_every_seed(fake_problem: Any) -> None:
    """Retrieval has no randomness: the seed cannot change which design comes back."""
    first = _knn(fake_problem)._sample(_batch([[0.3, 1.4]]), n=1)
    other = _knn(fake_problem)
    other.seed = 7
    np.testing.assert_array_equal(first, other._sample(_batch([[0.3, 1.4]]), n=1))


def test_knn_with_larger_k_averages_its_neighbors(fake_problem: Any) -> None:
    """k=2 at the midpoint of two briefs returns the mean of their designs."""
    designs = _knn(fake_problem, k=2)._sample(_batch([[0.3, 1.5]]), n=1)
    np.testing.assert_allclose(designs[0], 0.3, atol=1e-6)


def test_volume_matching_hits_the_requested_fraction() -> None:
    """The rescale moves the mean to the target without moving material around."""
    design = np.zeros((1, *SHAPE))
    design[0, :4] = 0.5
    matched = match_volume_fraction(design, np.array([0.3]))
    assert abs(matched.mean() - 0.3) < 1e-6
    assert (matched[0, 4:] == 0).all()


def test_ridge_map_reproduces_a_linear_brief_to_design_map(fake_problem: Any) -> None:
    """A degree-1 fit to data that is exactly linear in the conditions predicts it exactly."""
    rng = np.random.default_rng(0)
    conditions = rng.uniform(size=(20, 2))
    slope = rng.normal(size=(2, int(np.prod(SHAPE))))
    designs = 0.5 + np.einsum("nc,cp->np", conditions, slope)
    features = polynomial_features(conditions, 1)
    weights = np.linalg.lstsq(features, designs, rcond=None)[0]
    model = LinearRegression(
        weights=weights,
        design_shape=SHAPE,
        degree=1,
        problem=fake_problem,
        problem_id="fake",
        seed=1,
        device=th.device("cpu"),
        condition_keys=KEYS,
    )
    query = [[0.25, 0.75]]
    expected = (0.5 + np.einsum("nc,cp->np", np.array(query), slope)).reshape(1, *SHAPE)
    np.testing.assert_allclose(model._sample(_batch(query), n=1), expected, atol=1e-8)


def _resolved(path: Path, name: str, payload: dict[str, Any]) -> SimpleNamespace:
    th.save(payload, path / name)
    return SimpleNamespace(files={name: str(path / name)}, run_config={})


def test_knn_package_loads_through_the_restricted_unpickler(fake_problem: Any, tmp_path: Path) -> None:
    """The payload the fit script saves must rebuild under `weights_only=True`."""
    payload = {
        "conditions": th.from_numpy(TRAIN_CONDITIONS),
        "designs": th.from_numpy(TRAIN_DESIGNS.astype(np.float16)),
        "scale": th.from_numpy(TRAIN_CONDITIONS.std(axis=0)),
        "condition_keys": list(KEYS),
        "k": 1,
        "distance_weighted": False,
        "match_volume": False,
    }
    model = KNNRetrieval.build(
        _resolved(tmp_path, "knn.pth", payload),
        fake_problem,
        th.device("cpu"),
        problem_id="fake",
        seed=1,
        condition_keys=KEYS,
    )
    stored = TRAIN_DESIGNS[1].astype(np.float16).astype(np.float32)  # packages keep designs at half precision
    np.testing.assert_array_equal(model._sample(_batch([[0.41, 2.1]]), n=1)[0], stored)


def test_ridge_package_loads_through_the_restricted_unpickler(fake_problem: Any, tmp_path: Path) -> None:
    """The payload the fit script saves must rebuild under `weights_only=True`."""
    payload = {
        "weights": th.zeros(3, int(np.prod(SHAPE))),
        "design_shape": list(SHAPE),
        "condition_keys": list(KEYS),
        "degree": 1,
        "ridge": 1e-2,
        "match_volume": False,
        "train_r2": 0.5,
    }
    model = LinearRegression.build(
        _resolved(tmp_path, "linear_regression.pth", payload),
        fake_problem,
        th.device("cpu"),
        problem_id="fake",
        seed=1,
        condition_keys=KEYS,
    )
    assert model._sample(_batch([[0.3, 1.0]]), n=1).shape == (1, *SHAPE)


def test_size_column_counts_only_what_each_baseline_fitted(fake_problem: Any) -> None:
    """kNN fitted one scale per condition. Ridge fitted one weight per feature and pixel."""
    assert _parameter_count(_knn(fake_problem)) == len(KEYS)
    weights = np.zeros((5, int(np.prod(SHAPE))))
    model = LinearRegression(
        weights=weights,
        design_shape=SHAPE,
        degree=2,
        problem=fake_problem,
        problem_id="fake",
        seed=1,
        device=th.device("cpu"),
        condition_keys=KEYS,
    )
    assert _parameter_count(model) == weights.size
