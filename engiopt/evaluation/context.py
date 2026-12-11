"""Shared state for one model-vs-reference comparison.

The context exists so that metrics compose without recomputing. Ten metrics that
each need the flattened designs flatten once; the whole optimality-gap family
shares a single pass of the optimizer instead of running it once per metric.

Anything expensive is a `cached_property`, so it is paid for only if some
selected metric actually asks for it.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from functools import cached_property
import inspect
import time
from typing import Any, Literal, TYPE_CHECKING

from gymnasium import spaces
import numpy as np

from engiopt import metrics as metrics_mod

if TYPE_CHECKING:
    from collections.abc import Callable

    from datasets import Dataset
    from engibench.core import Problem
    import numpy.typing as npt


def _as_arrays(conditions: dict[str, Any] | None) -> dict[str, Any]:
    """Give array-valued conditions back their array type before constraint checking.

    A HuggingFace dataset hands back thermoelastic2d's boundary matrices as
    nested lists, and EngiBench's bound checks compare them numerically, which
    raises `TypeError: '<=' not supported between 'float' and 'list'`.
    """
    return {key: np.asarray(value) if isinstance(value, list) else value for key, value in (conditions or {}).items()}


class MultiObjectiveScalarizationError(ValueError):
    """Raised when a multi-objective problem has no declared scalarization.

    Averaging or summing objectives with different units and different intended
    priorities produces a number that looks fine and means nothing, so the
    evaluator refuses rather than guessing.
    """

    def __init__(self, problem_id: str, objective_names: list[str]) -> None:
        super().__init__(
            f"{problem_id!r} has {len(objective_names)} objectives ({', '.join(objective_names)}) but the eval "
            "spec does not say how to combine them. Set `objective_weights` for fixed weights, or "
            "`objective_weight_condition` when the trade-off is a per-sample condition (thermoelastic2d's "
            "`weight`). Summing or averaging objectives with different units is not a valid default."
        )


def has_default_start(problem: Any) -> bool:
    """Whether the problem's optimizer can be run without being handed a starting design.

    Read off the signature: a first argument that defaults to None is how an
    EngiBench problem says it will build its own initial design.
    """
    parameters = list(inspect.signature(problem.optimize).parameters.values())
    return bool(parameters) and parameters[0].default is None


# Problems whose optimizer must be handed a starting design, and so have no
# default start of their own. A run from scratch starts where their dataset's
# runs started. EngiBench pull request 291 moves this into the problems
# themselves. Once it is released this lookup can be deleted.
PROBLEMS_STARTED_AS_THEIR_DATASET_WAS = ("photonics2d", "thermoelastic2d")


def dataset_starting_design(problem: Any, problem_id: str) -> Any:
    """What to hand the optimizer for a from-scratch run, on a problem whose optimizer requires a start.

    - photonics2d: a field of 0.5 with small random noise. Every dataset row was
      optimized from the same field, the first `random_design(noise=0.001)` of
      a problem seeded with 0, so every condition gets that one field.
    - thermoelastic2d: nothing. Its solver builds uniform material at the
      volume fraction itself when handed no start.
    """
    if problem_id == "photonics2d":
        problem.reset(seed=0)
        return problem.random_design(noise=0.001)[0]
    return None


@dataclass
class OptimizationResults:
    """Per-sample outputs of the simulator/optimizer pass.

    Computing these is the expensive part of evaluation -- one optimizer run and
    two simulations per sample -- so every performance metric reads from one
    shared instance.
    """

    trajectories: list[npt.NDArray[Any]] = field(default_factory=list)
    """Per design, the optimality gap at every optimizer call of its re-optimization."""
    reference_objectives: list[float] = field(default_factory=list)
    """Per design, the reference optimum's objective for its conditions, scalarized like the gaps.

    The scale a gap is read against: five percent of this is what "near optimal" means.
    """
    iog: list[float] = field(default_factory=list)
    """Initial optimality gap: how far each generated design starts from the reference optimum."""
    cog: list[float] = field(default_factory=list)
    """Sum of the optimality gaps over each design's re-optimization history."""
    fog: list[float] = field(default_factory=list)
    """Final optimality gap at the end of re-optimization."""
    optimizer_seconds: list[float] = field(default_factory=list)
    """Per design, the wall-clock seconds its whole optimizer run took."""


@dataclass
class EvaluationContext:
    """Everything a metric may read about one generator's output.

    Attributes:
        problem: The EngiBench problem being evaluated against.
        problem_id: Registry key for the problem, used in leaderboard rows.
        gen_designs: Generated designs, `(n_samples, *design_shape)`.
        ref_designs: Reference (dataset-optimal) designs for the same conditions.
        conditions: The conditions each design was asked to satisfy.
        sigma: Gaussian-kernel bandwidth for the kernel metrics, or None to use
            the median pairwise distance of the training designs; see `kernel_sigma`.
        volfrac_tol: Tolerance used by the volume-fraction violation check.
        volume_condition: Name of the condition holding the volume-fraction
            budget a design must hit, when the problem has one. Declared by the
            spec rather than guessed, so a problem without a volume budget
            (photonics2d) is not silently scored against a missing column.
        sample_seconds: Wall-clock seconds the generator took to produce
            `gen_designs`, recorded as leaderboard provenance.
        objective_weights: Fixed weights over `problem.objectives`, used to
            reduce a multi-objective result to one number.
        objective_weight_condition: Name of a per-sample condition carrying the
            trade-off instead. thermoelastic2d's `weight` splits the first two
            objectives as `(w, 1 - w)`; any remaining objectives get zero.
        train_designs_fn: Returns the training split's designs. Deferred behind
            a callable so that fetching the split is paid for only when a
            memorization metric actually runs, and shared across every model
            in a sweep.
        resample_permuted: Re-runs the generator on a permutation of the same
            conditions, with the same latent draw. `None` when the comparison is
            unavailable -- an unconditional problem, or a context built directly
            from arrays rather than from a live generator.
    """

    problem: Problem
    problem_id: str
    gen_designs: npt.NDArray[Any]
    ref_designs: npt.NDArray[Any]
    conditions: Dataset | None = None
    sigma: float | None = None
    volfrac_tol: float = 0.01
    volume_condition: str | None = None
    sample_seconds: float | None = None
    objective_weights: tuple[float, ...] | None = None
    objective_weight_condition: str | None = None
    train_designs_fn: Callable[[], npt.NDArray[Any]] | None = None
    aggregation: Literal["mean", "median"] = "mean"
    """How a metric with one value per design is collapsed into a column; see `reduce`."""
    model_params: int | None = None
    """Trainable parameter count of the generator, when it is a network."""
    train_seconds: float | None = None
    """Wall-clock seconds spent in the gradient steps of training, when the checkpoint records it."""
    n_train_steps: int | None = None
    """Passes of the training loop that produced the checkpoint, when it records them."""
    default_start_fn: Callable[[], OptimizationResults | None] | None = None
    """Returns the optimizer runs from the problem's own default start, one per condition.

    Deferred behind a callable for the same reason as `train_designs_fn`: the
    runs depend on the conditions and not on the model, so one set is shared by
    every model in a sweep and paid for only when a metric asks.
    """
    resample_permuted: Callable[[npt.NDArray[Any]], npt.NDArray[Any]] | None = None

    @property
    def n_samples(self) -> int:
        """Number of generated designs under comparison."""
        return len(self.gen_designs)

    @property
    def is_dict_space(self) -> bool:
        """Whether the problem uses a `spaces.Dict` design space needing flatten/unflatten."""
        return isinstance(self.problem.design_space, spaces.Dict)

    def reduce(self, values: Any) -> float:
        """Collapse one value per generated design into the column's single number.

        `iog`, `cog`, `fog` and the per-design distances are each a vector with
        one entry per generated design. Which single number that vector becomes
        is a policy, not a measurement: a mean is pulled by one diverged design,
        a median is not, and two boards that chose differently are not comparable.
        So the choice is declared once (`EvalSpec.aggregation`), recorded in the
        row, and applied here rather than hard-coded metric by metric.

        Rates such as `viol` are fractions, not per-design
        averages, and do not pass through this.

        Args:
            values: One value per generated design.

        Returns:
            The mean or median per the declared policy; NaN for no designs.
        """
        array = np.asarray(values, dtype=float)
        if array.size == 0:
            return float("nan")
        return float(np.median(array) if self.aggregation == "median" else np.mean(array))

    @cached_property
    def gen_flat(self) -> npt.NDArray[Any]:
        """Generated designs flattened to `(n_samples, -1)`."""
        return np.asarray(self.gen_designs).reshape(self.n_samples, -1)

    @cached_property
    def ref_flat(self) -> npt.NDArray[Any]:
        """Reference designs flattened to `(n_samples, -1)`, unpacking dict spaces."""
        if not self.is_dict_space:
            return np.asarray(self.ref_designs).reshape(len(self.ref_designs), -1)
        flattened = [np.asarray(spaces.flatten(self.problem.design_space, design)) for design in self.ref_designs]
        return np.asarray(flattened)

    @cached_property
    def train_designs(self) -> npt.NDArray[Any] | None:
        """Flattened training designs, or None when the problem has no training split.

        Fetched once, through `train_designs_fn`, and only when a memorization
        metric asks. A split whose flattened width does not match the generated
        designs is treated as absent rather than raising: it makes the check
        unavailable, which is not a reason to fail an evaluation.
        """
        if self.train_designs_fn is None:
            return None
        train = np.asarray(self.train_designs_fn())
        if not len(train):
            return None
        flat = train.reshape(len(train), -1)
        return flat if flat.shape[1] == self.gen_flat.shape[1] else None

    @cached_property
    def kernel_sigma(self) -> float:
        """The bandwidth the kernel metrics use.

        The value the spec pinned, if it pinned one. Otherwise the median
        pairwise distance of the training designs, in whatever space this
        context holds, so the kernel is neither saturated nor empty on any
        problem; the reference designs stand in when there is no training split.
        Subsampled with a fixed seed, so the value is reproducible, and recorded
        in every published row.
        """
        if self.sigma is not None:
            return float(self.sigma)
        basis = self.train_designs if self.train_designs is not None and len(self.train_designs) > 1 else self.ref_flat
        return metrics_mod.compute_median_sigma(basis)

    def nearest_train_distance(self, designs: npt.NDArray[Any]) -> npt.NDArray[Any]:
        """Per-design RMS distance from each of `designs` to the closest training design.

        Divided by the square root of the design dimension so it reads as a
        per-element deviation, the same on a 50 by 100 grid as on an 8 by 10 one.
        Requires `train_designs`.
        """
        from scipy.spatial.distance import cdist

        distances = cdist(designs, self.train_designs, "euclidean")
        return np.asarray(distances.min(axis=1) / np.sqrt(designs.shape[1]))

    @cached_property
    def permuted_designs(self) -> npt.NDArray[Any] | None:
        """Designs the generator produces when the conditions are shuffled between samples.

        Same latent draw, same model, different conditions. A model that reads its
        conditions produces something different; a model that ignores them
        produces the identical batch in a different order at best, and an
        identical batch outright at worst. Comparing the two is what turns "this
        model declares itself conditional" into a measurement.
        """
        if self.resample_permuted is None or self.n_samples < 2:  # noqa: PLR2004 - a permutation needs two rows
            return None
        # Derangement by rotation: every sample is scored against a condition
        # that belongs to some *other* sample, with no fixed points to dilute
        # the signal, and no RNG to make the metric irreproducible.
        permutation = np.roll(np.arange(self.n_samples), 1)
        permuted = self.resample_permuted(permutation)
        return None if permuted is None else np.asarray(permuted).reshape(self.n_samples, -1)

    def condition_at(self, index: int) -> dict[str, Any] | None:
        """Conditions for sample `index`, or None when the problem is unconditional."""
        return self.conditions[index] if self.conditions is not None else None

    def design_for_solver(self, index: int) -> Any:
        """Generated design `index` in the shape the simulator and optimizer expect."""
        if self.is_dict_space:
            return spaces.unflatten(self.problem.design_space, self.gen_designs[index])
        return self.gen_designs[index]

    @property
    def objective_names(self) -> list[str]:
        """Names of the problem's objectives, in the order the simulator returns them."""
        return [name for name, _direction in self.problem.objectives]

    @cached_property
    def objective_signs(self) -> npt.NDArray[Any]:
        """`+1` for objectives to minimize, `-1` for objectives to maximize.

        A raw `objective - baseline` difference only means "worse than the
        reference" when the objective is being minimized. photonics2d maximizes
        `total_overlap`, so there a *positive* difference means the design is
        better; flipping its sign keeps every gap pointing the same way and lets
        `iog`, `cog`, and `fog` stay honestly registered as lower-is-better.
        """
        signs = []
        for _name, direction in self.problem.objectives:
            label = getattr(direction, "name", str(direction))
            signs.append(-1.0 if "MAXIMIZE" in label.upper() else 1.0)
        return np.asarray(signs, dtype=float)

    def weights_at(self, index: int) -> npt.NDArray[Any] | None:
        """Weights used to scalarize sample `index`'s objective vector.

        Returns None for single-objective problems, where no choice is needed.

        Raises:
            MultiObjectiveScalarizationError: If the problem has several
                objectives and the spec declares no way to combine them.
        """
        names = self.objective_names
        if len(names) <= 1:
            return None

        if self.objective_weight_condition is not None:
            conditions = self.condition_at(index) or {}
            trade_off = float(conditions[self.objective_weight_condition])
            # The declared convention: w on the first objective, (1 - w) on the
            # second, nothing on the rest. At w = 1 the second objective cannot
            # influence the gap at all, which is the whole point.
            weights = np.zeros(len(names))
            weights[0] = trade_off
            weights[1] = 1.0 - trade_off
            return weights

        if self.objective_weights is not None:
            if len(self.objective_weights) != len(names):
                msg = (
                    f"{self.problem_id!r} has {len(names)} objectives but the spec declares "
                    f"{len(self.objective_weights)} weights."
                )
                raise ValueError(msg)
            return np.asarray(self.objective_weights, dtype=float)

        raise MultiObjectiveScalarizationError(self.problem_id, names)

    def scalarize_gap(self, gap: Any, index: int) -> float:
        """Reduce one sample's raw `objective - baseline` vector to a single number.

        Two corrections are applied, in this order:

        1. Objective direction, so a positive result always means "worse than
           the reference optimum" even for maximized objectives.
        2. The declared weights, so objectives the sample does not care about
           cannot influence its score.

        Both are linear, so applying them to the gap is equivalent to applying
        them to the objectives before differencing.
        """
        array = np.atleast_1d(np.asarray(gap, dtype=float))
        signed = array * self.objective_signs[: array.size]
        if array.size == 1:
            return float(signed[0])
        weights = self.weights_at(index)
        if weights is None:  # more values than objectives should not happen
            raise MultiObjectiveScalarizationError(self.problem_id, self.objective_names)
        return float(np.dot(weights[: array.size], signed))

    @cached_property
    def optimization(self) -> OptimizationResults:
        """Run the optimizer and simulator over every sample (expensive).

        All three optimality gaps are measured against the same baseline -- the
        simulated objective of the reference (dataset-optimal) design for the
        same conditions:

        - `iog` is the gap *before* any re-optimization: how good the generated
          design already is.
        - `cog` accumulates the gap over the whole re-optimization trajectory.
        - `fog` is the gap once re-optimization has finished.

        Every gap is passed through `scalarize_gap`, which flips maximized
        objectives and applies the spec's declared weights. All three metrics
        are therefore lower-is-better on every problem, and an objective a
        sample does not care about cannot influence its score.
        """
        results = OptimizationResults()
        for i in range(self.n_samples):
            conditions = self.condition_at(i)
            design = self.design_for_solver(i)

            self.problem.reset()
            started_at = time.perf_counter()
            _, opt_history = self.problem.optimize(design, config=conditions)
            results.optimizer_seconds.append(time.perf_counter() - started_at)
            self.problem.reset()
            reference_optimum = self.problem.simulate(self.ref_designs[i], config=conditions)
            gaps = metrics_mod.optimality_gap(opt_history, reference_optimum)
            self.problem.reset()
            generated_objective = self.problem.simulate(design, config=conditions)

            results.iog.append(self.scalarize_gap(np.asarray(generated_objective) - np.asarray(reference_optimum), i))
            results.cog.append(sum(self.scalarize_gap(step_gap, i) for step_gap in gaps))
            results.fog.append(self.scalarize_gap(gaps[-1], i))
            results.trajectories.append(np.asarray([self.scalarize_gap(step_gap, i) for step_gap in gaps], dtype=float))
            results.reference_objectives.append(self.scalarize_gap(np.asarray(reference_optimum), i))
        return results

    def optimize_from_default_start(self) -> OptimizationResults | None:
        """Run the optimizer from the problem's own default start, once per condition (expensive).

        This is what producing a design costs with no model at all, and so the
        price every model is compared against. The generated designs play no
        part: only the conditions and the reference designs are read. The gaps
        are measured against the same reference optimum as `optimization`, so
        the two sets of paths are directly comparable.

        beams2d and heatconduction2d build their own start when handed none.
        photonics2d and thermoelastic2d require one, so they start where their
        dataset's runs started. The optimizer itself runs as shipped in every
        case. Returns None for any other problem that requires a start.
        """
        builds_its_own_start = has_default_start(self.problem)
        if not builds_its_own_start and self.problem_id not in PROBLEMS_STARTED_AS_THEIR_DATASET_WAS:
            return None
        results = OptimizationResults()
        for i in range(self.n_samples):
            conditions = self.condition_at(i)
            starting_design = None
            if not builds_its_own_start:
                starting_design = dataset_starting_design(self.problem, self.problem_id)
            self.problem.reset()
            started_at = time.perf_counter()
            _, opt_history = self.problem.optimize(starting_design, config=conditions)
            results.optimizer_seconds.append(time.perf_counter() - started_at)
            self.problem.reset()
            reference_optimum = self.problem.simulate(self.ref_designs[i], config=conditions)
            gaps = metrics_mod.optimality_gap(opt_history, reference_optimum)
            results.trajectories.append(np.asarray([self.scalarize_gap(step_gap, i) for step_gap in gaps], dtype=float))
            results.reference_objectives.append(self.scalarize_gap(np.asarray(reference_optimum), i))
        return results

    @cached_property
    def feasibility(self) -> list[bool]:
        """Whether each generated design is infeasible, judged before any solver runs.

        Deliberately independent of `optimization`. Feasibility is a property of
        the design as generated, so it must survive the optimizer refusing to
        start from an invalid one -- exactly the case where the answer matters
        most. Keeping it separate also means asking for `viol` alone costs a
        constraint check rather than a full optimization pass.
        """
        return [self.is_infeasible(self.design_for_solver(i), self.condition_at(i)) for i in range(self.n_samples)]

    def is_infeasible(self, design: Any, conditions: dict[str, Any] | None) -> bool:
        """Whether one generated design fails the problem's declared feasibility.

        Two sources, both of which the problem itself defines:

        1. `problem.check_constraints`, EngiBench's own contract -- the design
           must lie in the design space and satisfy every declared constraint.
           This is what a new problem gets for free.
        2. The volume-fraction budget named by the spec's `volume_condition`,
           when the problem has one. Missing that target is a design failing to
           honor its conditions rather than an invalid design, and no EngiBench
           constraint covers it.

        A problem with neither -- photonics2d has no volume budget -- is scored
        on (1) alone, rather than reporting NaN.
        """
        violations = self.problem.check_constraints(self._as_space_dtype(design), _as_arrays(conditions))
        if getattr(violations, "violations", None):
            return True
        if self.volume_condition is not None and conditions is not None:
            target = conditions.get(self.volume_condition)
            # An explicit None test, so a legitimate target of 0.0 still counts.
            if target is not None:
                return bool(np.abs(np.mean(design) - float(target)) >= self.volfrac_tol)
        return False

    def _as_space_dtype(self, design: Any) -> Any:
        """Cast a design to the design space's own dtype before the membership check.

        `Box.contains` requires a safely castable dtype, so a float64 design is
        rejected by a float32 space no matter what its values are -- which would
        mark thermoelastic2d's own dataset-optimal designs infeasible. The cast
        makes the check about the values, which is what it is meant to test.
        """
        space = self.problem.design_space
        dtype = getattr(space, "dtype", None)
        if self.is_dict_space or dtype is None:
            return design
        return np.asarray(design).astype(dtype, copy=False)
