import numpy as np
try:
    import emcee
    EMCEE_AVAILABLE = True
except ImportError:
    EMCEE_AVAILABLE = False
from ..solvers.scipy import solve_scipy


def fit_emcee(model, experiment, parameters=None, nwalkers=32, nsteps=1000, **kwargs):
    if not EMCEE_AVAILABLE:
        raise ImportError("emcee is not installed")
    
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
    
    def log_likelihood(params):
        for i, p_name in enumerate(param_names):
            model.parameters[p_name].value = params[i]
        
        total_log_likelihood = 0.0
        for run in experiment.runs:
            solution = solve_scipy(model, t_span=[run.t[0], run.t[-1]], t_eval=run.t)
            
            for obs_name, obs_values in run.observations.items():
                if obs_name in solution.quantities:
                    predicted = solution.quantities[obs_name]
                    sigma = np.std(obs_values - predicted) if len(obs_values) > 1 else 1.0
                    log_likelihood = -0.5 * np.sum(((predicted - obs_values) / sigma) ** 2)
                    total_log_likelihood += log_likelihood
        
        return total_log_likelihood
    
    def log_prior(params):
        for i, (param_val, (low, high)) in enumerate(zip(params, bounds)):
            if param_val < low or param_val > high:
                return -np.inf
        return 0.0
    
    def log_posterior(params):
        lp = log_prior(params)
        if not np.isfinite(lp):
            return -np.inf
        return lp + log_likelihood(params)
    
    ndim = len(param_names)
    pos = np.array(initial_values) + 1e-4 * np.random.randn(nwalkers, ndim)
    
    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_posterior, **kwargs)
    sampler.run_mcmc(pos, nsteps, progress=False)
    
    samples = sampler.get_chain(flat=True)
    
    for i, p_name in enumerate(param_names):
        model.parameters[p_name].value = np.median(samples[:, i])
    
    return sampler

