import numpy as np
from ..experiment.experiment import Experiment
from ..experiment.run import Run
from ..solvers.scipy import solve_scipy


def generate_data(model, runs_spec=None, noise_level=0.0, detection_limit=None, 
                  missing_probability=0.0, transform_func=None, return_experiment=True):
    if runs_spec is None:
        runs_spec = [{"t_span": [0, 10], "t_eval": None}]
    
    runs = []
    
    for spec in runs_spec:
        t_span = spec.get("t_span", [0, 10])
        t_eval = spec.get("t_eval", None)
        
        if t_eval is None:
            n_points = spec.get("n_points", 100)
            t_eval = np.linspace(t_span[0], t_span[1], n_points)
        
        conditions = spec.get("conditions", {})
        
        for q_name, q in model.quantities.items():
            if q_name in conditions:
                q.initial_value = conditions[q_name]
            elif "initial_values" in conditions and q_name in conditions["initial_values"]:
                q.initial_value = conditions["initial_values"][q_name]
        
        for p_name, p in model.parameters.items():
            if p_name in conditions:
                p.value = conditions[p_name]
            elif "parameters" in conditions and p_name in conditions["parameters"]:
                p.value = conditions["parameters"][p_name]
        
        solution = solve_scipy(model, t_span=t_span, t_eval=t_eval)
        
        observations = {}
        for q_name, q_values in solution.quantities.items():
            values = q_values.copy()
            
            if transform_func:
                values = transform_func(values)
            
            if noise_level > 0:
                noise = np.random.normal(0, noise_level * np.abs(values), size=len(values))
                values = values + noise
            
            if detection_limit is not None:
                values = np.maximum(values, detection_limit)
            
            if missing_probability > 0:
                mask = np.random.random(len(values)) < missing_probability
                values[mask] = np.nan
            
            observations[q_name] = values
        
        run_metadata = spec.get("metadata", {})
        run_conditions = conditions.copy()
        
        run = Run(t=t_eval, observations=observations, metadata=run_metadata, conditions=run_conditions)
        runs.append(run)
    
    if return_experiment:
        experiment_metadata = {}
        return Experiment(runs=runs, metadata=experiment_metadata)
    else:
        return runs

