import numpy as np

from sympympy.model import Model
from sympympy.experiment import Run, Experiment

from typing import Tuple, Optional


def generate_run(
    model: Model,
    tspan: Tuple[float, float],
    name: Optional[str] = None,
    t_eval: Optional[np.ndarray] = None,
    variance_mean: float = 0.0,
    variance_std: float = 0.1,
    bias_mean: float = 0.0,
    bias_std: float = 0.1,
    clip: Optional[Tuple[float, float]] = None,
    seed: Optional[int] = None,
) -> Run:
    """Generate a synthetic Run from a model.

    Args:
        model: Model to simulate
        tspan: Time span for the simulation
        name: Name of the Run
        t_eval: Time points at which to evaluate the simulation. If not provided, it will be randomly sampled from the time span.
        variance_mean: Mean of the variance of the random normal noise
        variance_std: Standard deviation of the variance of the random normal noise
        bias_mean: Mean of the bias of the observations
        bias_std: Standard deviation of the bias of the random normal noise
        clip: Tuple of (min, max) values to clip the observations
        seed: Seed for the random number generator

    Returns:
        Run: A synthetic Run from the model
    """
    pass


def generate_experiment(
    model: Model,
    tspan_min_range: Tuple[float, float],
    tspan_max_range: Tuple[float, float],
    n_runs: int = 5,
    n_replicates: int = 3,
    name: Optional[str] = None,
    variance_mean: float = 0.0,
    variance_std: float = 0.1,
    bias_mean: float = 0.0,
    bias_std: float = 0.1,
    clip: Optional[Tuple[float, float]] = None,
    seed: Optional[int] = None,
) -> Experiment:
    """Generate a synthetic Experiment from a model.

    An Experiment is a collection of Runs, where each Run has different conditions and time points.

    Args:
        model: Model to simulate
        tspan: Time span for the simulation
        name: Name of the Experiment
        t_eval: Time points at which to evaluate the simulation. If not provided, it will be randomly sampled from the time span.
        variance_mean: Mean of the variance of the random normal noise
        variance_std: Standard deviation of the variance of the random normal noise
        bias_mean: Mean of the bias of the observations
        bias_std: Standard deviation of the bias of the random normal noise
        clip: Tuple of (min, max) values to clip the observations
        seed: Seed for the random number generator

    Returns:
        Experiment: A synthetic Experiment from the model
    """
    pass
