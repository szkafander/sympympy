import numpy as np
from scipy.integrate import odeint


class Solution:
    def __init__(self, t, quantities):
        self.t = t
        self.quantities = quantities


def solve_scipy(model, t_span, t_eval=None, **kwargs):
    if t_eval is None:
        t_eval = np.linspace(t_span[0], t_span[1], 100)
    
    quantity_list = list(model.quantities.values())
    
    initial_values = []
    for q in quantity_list:
        if q.initial_value is not None:
            initial_values.append(q.initial_value)
        elif q.value is not None:
            initial_values.append(q.value)
        else:
            initial_values.append(0.0)
    
    param_values = {}
    for p in model.parameters.values():
        if p.value is not None:
            param_values[p.name] = p.value
    
    if model.ode_method:
        def ode_func(y, t):
            for i, q in enumerate(quantity_list):
                q.value = y[i]
            for p_name, p_val in param_values.items():
                model.parameters[p_name].value = p_val
            dydt = model.ode_method(model)
            return np.array([float(d) for d in dydt])
    else:
        ode_func_compiled = model._compile_transports_to_ode()
        if ode_func_compiled is None:
            raise ValueError("No ODE method or transports defined")
        
        def ode_func(y, t):
            for i, q in enumerate(quantity_list):
                q.value = y[i]
            for p_name, p_val in param_values.items():
                model.parameters[p_name].value = p_val
            
            dydt = ode_func_compiled()
            return np.array(dydt)
    
    solution = odeint(ode_func, initial_values, t_eval, **kwargs)
    
    quantities_dict = {}
    for i, q in enumerate(quantity_list):
        quantities_dict[q.name] = solution[:, i]
    
    return Solution(t_eval, quantities_dict)

