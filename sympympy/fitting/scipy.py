import numpy as np
from scipy.optimize import minimize
from ..solvers.scipy import solve_scipy


def fit_scipy(model, experiment, parameters=None, **kwargs):
    if parameters is None:
        parameters = list(model.parameters.keys())
    
    param_names = [p if isinstance(p, str) else p.name for p in parameters]
    
    initial_values = []
    bounds = []
    for p_name in param_names:
        param = model.parameters[p_name]
        if param.value is not None:
            initial_values.append(param.value)
        else:
            initial_values.append(1.0)
        
        if param.bounds is not None:
            bounds.append(param.bounds)
        else:
            bounds.append((0, np.inf))
    
    def objective(params):
        for i, p_name in enumerate(param_names):
            model.parameters[p_name].value = params[i]
        
        total_error = 0.0
        for run in experiment.runs:
            solution = solve_scipy(model, t_span=[run.t[0], run.t[-1]], t_eval=run.t)
            
            for obs_name, obs_values in run.observations.items():
                if obs_name in solution.quantities:
                    predicted = solution.quantities[obs_name]
                    error = np.sum((predicted - obs_values) ** 2)
                    total_error += error
        
        return total_error
    
    result = minimize(objective, initial_values, bounds=bounds, **kwargs)
    
    for i, p_name in enumerate(param_names):
        model.parameters[p_name].value = result.x[i]
    
    return result

