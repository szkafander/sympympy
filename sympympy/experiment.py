import numpy as np

from typing import Dict, List, Optional, Any


class Run:
    def __init__(
        self,
        t: np.ndarray,
        observations: Dict[str, np.ndarray],
        conditions: Dict[str, Any],
        name: Optional[str] = None,
    ) -> None:
        self.t = t
        self.observations = observations
        self.conditions = conditions
        self.name = name


class Experiment:
    def __init__(
        self,
        runs: List[Run],
        name: Optional[str] = None,
    ) -> None:
        self.name = name
        self.runs = runs
