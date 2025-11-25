import numpy as np


class Run:
    def __init__(self, t, observations=None, metadata=None, conditions=None):
        self.t = np.asarray(t)
        self.observations = observations if observations is not None else {}
        self.metadata = metadata if metadata is not None else {}
        self.conditions = conditions if conditions is not None else {}
        
        if self.observations:
            for obs_name, obs_values in self.observations.items():
                if len(self.t) != len(obs_values):
                    raise ValueError(f"Time array and observation '{obs_name}' must have the same length")

