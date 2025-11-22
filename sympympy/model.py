"""Model class.

A Model object has:
- Quantities
- Parameters
- Transports

Quantities are state variables that can change over time.
Parameters are constants that cannot change over time.
Transports are reactions that change the values of quantities.
In addition, the model has a time variable, t, that can be used to simulate the model.

For example, this:

```
model = Model()
A = model.add_quantity("A", initial=100)
B = model.add_quantity("B", initial=0)
k = model.add_parameter("k", value=0.1)
a = model.add_parameter("a", value=1.0)
reaction_1 = model.add_transport("A_to_B", rate=k * A)
reaction_2 = model.add_transport("A_degradation", rate=a * np.e ** (-a * model.t))
```

defines a model with two quantities, A and B; A reacts to form B at a rate of k * A(t).

The model can be simulated by calling the `simulate` method:

```
import numpy as np

result = model.simulate(tspan=[0, 100], t_eval=np.linspace(0, 100, 1000))
```

which will return a dictionary of the values of the Quantities at each time point, and t_eval.
"""
import numpy as np

from sympympy.expression import Expression

from typing import Union, List, Callable, Optional, Dict, Any


class Quantity:
    def __init__(
        self,
        name: str,
        initial: float,
        is_nonnegative: bool = True
    ) -> None:
        self.name = name
        self.initial = initial
        self.value = initial
        self.is_nonnegative = is_nonnegative
    
    def __call__(self) -> float:
        """Make Quantity callable to return its current value."""
        return self.value
    
    def __repr__(self) -> str:
        """Return symbolic representation of the quantity."""
        return self.name
    
    # unary operations
    def __neg__(self):
        """Unary minus: -quantity"""
        return Expression(0, '-', self)
    
    def __pos__(self):
        """Unary plus: +quantity"""
        return self
    
    # arithmetic operations that return expression objects
    def __add__(self, other):
        return Expression(self, '+', other)
    
    def __radd__(self, other):
        return Expression(other, '+', self)
    
    def __sub__(self, other):
        return Expression(self, '-', other)
    
    def __rsub__(self, other):
        return Expression(other, '-', self)
    
    def __mul__(self, other):
        return Expression(self, '*', other)
    
    def __rmul__(self, other):
        return Expression(other, '*', self)
    
    def __truediv__(self, other):
        return Expression(self, '/', other)
    
    def __rtruediv__(self, other):
        return Expression(other, '/', self)
    
    def __pow__(self, other):
        return Expression(self, '**', other)
    
    def __rpow__(self, other):
        return Expression(other, '**', self)


class Parameter:
    def __init__(
        self,
        name: str,
        value: float
    ) -> None:
        self.name = name
        self.value = value
    
    def __call__(self) -> float:
        """Make Parameter callable to return its current value."""
        return self.value
    
    def __repr__(self) -> str:
        """Return symbolic representation of the parameter."""
        return self.name
    
    # unary operations
    def __neg__(self):
        """Unary minus: -parameter"""
        return Expression(0, '-', self)
    
    def __pos__(self):
        """Unary plus: +parameter"""
        return self
    
    # arithmetic operations that return expression objects
    def __add__(self, other):
        return Expression(self, '+', other)
    
    def __radd__(self, other):
        return Expression(other, '+', self)
    
    def __sub__(self, other):
        return Expression(self, '-', other)
    
    def __rsub__(self, other):
        return Expression(other, '-', self)
    
    def __mul__(self, other):
        return Expression(self, '*', other)
    
    def __rmul__(self, other):
        return Expression(other, '*', self)
    
    def __truediv__(self, other):
        return Expression(self, '/', other)
    
    def __rtruediv__(self, other):
        return Expression(other, '/', self)
    
    def __pow__(self, other):
        return Expression(self, '**', other)
    
    def __rpow__(self, other):
        return Expression(other, '**', self)


class Transport:
    def __init__(
        self,
        name: str,
        rate: Callable,
        source: Union[str, List[str], Quantity, List[Quantity]],
        target: Union[str, List[str], Quantity, List[Quantity]],
    ) -> None:
        self.name = name
        self.rate = rate
        self.source = source
        self.target = target


class Model:
    def __init__(self, name: Optional[str] = None) -> None:
        self.name = name
        self.quantities = {}
        self.parameters = {}
        self.transports = {}
        self.t = Quantity("t", initial=0.0)

    def add_quantity(self, name: str, initial: float):
        q = Quantity(name, initial)
        self.quantities[name] = q
        return q

    def add_parameter(self, name: str, value: float):
        p = Parameter(name, value)
        self.parameters[name] = p
        return p

    def add_transport(
        self, 
        name: str, 
        rate: Callable,
        source: Union[str, List[str], Quantity, List[Quantity]] = None,
        target: Union[str, List[str], Quantity, List[Quantity]] = None,
    ):
        t = Transport(name, rate, source, target)
        self.transports[name] = t
        return t

    def simulate(
        self,
        tspan: List[float],
        t_eval: Optional[np.ndarray] = None,
        **solver_kwargs: Dict[str, Any]
    ) -> Dict[str, Any]:
        from sympympy.solvers.ode import solve
        return solve(self, tspan, t_eval, **solver_kwargs)
    
    def summary(self) -> None:
        """Print a formatted summary of the model."""
        # helper function to format quantity/parameter references
        def format_ref(ref):
            if ref is None:
                return "None"
            if isinstance(ref, str):
                return ref
            if isinstance(ref, list):
                return ", ".join(format_ref(item) for item in ref)
            # assume it's a quantity object
            return ref.name
        
        # model name
        model_name = self.name if self.name else "Unnamed Model"
        print(f"Model: {model_name}")
        print(f"-" * (len(model_name) + 7))
        
        # quantities
        print(f"\nQuantities ({len(self.quantities)}):")
        if self.quantities:
            print(f"  {'Name':<15} {'Initial Value':<15}")
            print(f"  {'-' * 15} {'-' * 15}")
            for name, qty in sorted(self.quantities.items()):
                print(f"  {name:<15} {qty.initial:<15.6g}")
        else:
            print("  (none)")
        
        # parameters
        print(f"\nParameters ({len(self.parameters)}):")
        if self.parameters:
            print(f"  {'Name':<15} {'Value':<15}")
            print(f"  {'-' * 15} {'-' * 15}")
            for name, param in sorted(self.parameters.items()):
                print(f"  {name:<15} {param.value:<15.6g}")
        else:
            print("  (none)")
        
        # transports
        print(f"\nTransports ({len(self.transports)}):")
        if self.transports:
            for name, transport in sorted(self.transports.items()):
                print(f"\n  {name}:")
                print(f"    Rate:   {repr(transport.rate)}")
                print(f"    Source: {format_ref(transport.source)}")
                print(f"    Target: {format_ref(transport.target)}")
        else:
            print("  (none)")
