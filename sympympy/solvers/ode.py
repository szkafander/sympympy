"""ODE solver module for Model simulation."""
import numpy as np

from scipy.integrate import solve_ivp

from typing import Dict, List, Optional, Any, Union


def _normalize_quantity_reference(ref, model):
    """Normalize a quantity reference to a list of quantity names.
    
    Args:
        ref: Can be str, List[str], Quantity, or List[Quantity]
        model: Model instance to look up quantities
        
    Returns:
        List of quantity names (strings)
    """
    if ref is None:
        return []
    
    if isinstance(ref, str):
        return [ref]
    
    if isinstance(ref, list):
        result = []
        for item in ref:
            if isinstance(item, str):
                result.append(item)
            else:
                # assume it's a quantity object
                result.append(item.name)
        return result
    
    # assume it's a single quantity object
    return [ref.name]


def solve(
    model, 
    tspan: List[float], 
    t_eval: Optional[np.ndarray] = None,
    **solver_kwargs: Dict[str, Any]
) -> Dict[str, Any]:
    """Solve the ODE system defined by the model.
    
    Args:
        model: Model instance containing quantities, parameters, and transports
        tspan: Time span [t_start, t_end] for the simulation
        t_eval: Optional array of time points at which to evaluate the solution
        **solver_kwargs: Additional arguments to pass to solve_ivp
        
    Returns:
        Dictionary containing the values of quantities at each time point and t_eval
    """
    if t_eval is None:
        t_eval = np.linspace(tspan[0], tspan[1], 100)
    
    # get ordered list of quantity names for consistent indexing
    quantity_names = list(model.quantities.keys())
    n_quantities = len(quantity_names)
    
    # build initial condition vector
    y0 = np.array([model.quantities[name].initial for name in quantity_names])
    
    # create a mapping from quantity name to index
    name_to_idx = {name: i for i, name in enumerate(quantity_names)}
    
    # build ode function
    def ode_func(t, y):
        """ODE right-hand side function for solve_ivp."""
        # update model's time variable
        model.t.value = t
        
        # update all quantity values to current state
        for i, name in enumerate(quantity_names):
            model.quantities[name].value = y[i]
        
        # initialize derivatives
        dydt = np.zeros(n_quantities)
        
        # process each transport
        for transport_name, transport in model.transports.items():
            # evaluate rate function (no arguments - it reads from model state)
            rate_value = transport.rate()
            
            # get source and target quantity names
            source_names = _normalize_quantity_reference(transport.source, model)
            target_names = _normalize_quantity_reference(transport.target, model)
            
            # apply rate to sources (decrease) and targets (increase)
            for source_name in source_names:
                if source_name in name_to_idx:
                    dydt[name_to_idx[source_name]] -= rate_value
            
            for target_name in target_names:
                if target_name in name_to_idx:
                    dydt[name_to_idx[target_name]] += rate_value
        
        return dydt
    
    # solve ode using scipy's solve_ivp
    sol = solve_ivp(
        ode_func,
        tspan,
        y0,
        t_eval=t_eval,
        **solver_kwargs
    )
    
    # build result dictionary
    result = {
        't': sol.t,
    }
    
    # add quantity values
    for i, name in enumerate(quantity_names):
        result[name] = sol.y[i]
    
    return result

