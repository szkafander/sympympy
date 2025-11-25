from .quantity import Quantity
from .parameter import Parameter
from .transport import Transport


class Model:
    def __init__(self, quantities=None, parameters=None, transports=None):
        self.quantities = {}
        self.parameters = {}
        self.transports = []
        self.ode_method = None
        
        if quantities:
            for q in quantities:
                self.add_quantity(q)
        
        if parameters:
            for p in parameters:
                self.add_parameter(p)
        
        if transports:
            for t in transports:
                self.add_transport(t)
    
    def add_quantity(self, quantity, **kwargs):
        if isinstance(quantity, str):
            quantity = Quantity(quantity, **kwargs)
        elif kwargs:
            for key, value in kwargs.items():
                setattr(quantity, key, value)
        self.quantities[quantity.name] = quantity
        return quantity
    
    def add_parameter(self, parameter, **kwargs):
        if isinstance(parameter, str):
            parameter = Parameter(parameter, **kwargs)
        elif kwargs:
            for key, value in kwargs.items():
                setattr(parameter, key, value)
        self.parameters[parameter.name] = parameter
        return parameter
    
    def add_transport(self, transport):
        self.transports.append(transport)
        return transport
    
    def _compile_transports_to_ode(self):
        if not self.transports:
            return None
        
        quantity_list = list(self.quantities.values())
        
        def make_ode_func(transports_list, qty_list):
            def ode_func():
                ode_vals = [0.0] * len(qty_list)
                
                for transport in transports_list:
                    sources = transport.source if isinstance(transport.source, list) else [transport.source]
                    target = transport.target
                    
                    rate_val = transport._eval_rate()
                    
                    for i, q in enumerate(qty_list):
                        if q in sources:
                            ode_vals[i] = ode_vals[i] - rate_val
                        if target == q:
                            ode_vals[i] = ode_vals[i] + rate_val
                
                return ode_vals
            
            return ode_func
        
        return make_ode_func(self.transports, quantity_list)
    
    def simulate(self, t_span, **kwargs):
        from ..solvers.scipy import solve_scipy
        return solve_scipy(self, t_span, **kwargs)
    
    def generate_data(self, **kwargs):
        from ..data.generation import generate_data
        return generate_data(self, **kwargs)
    
    def fit(self, experiment, parameters=None, **kwargs):
        from ..fitting.scipy import fit_scipy
        return fit_scipy(self, experiment, parameters, **kwargs)

