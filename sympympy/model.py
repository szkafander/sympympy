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
import copy

from sympympy.expression import Expression

from typing import Union, List, Callable, Optional, Dict, Any


class Quantity:
    def __init__(
        self,
        name: str,
        initial: Optional[float] = None,
        is_nonnegative: bool = True
    ) -> None:
        self.name = name
        self.initial = initial
        self.value = initial if initial is not None else None
        self.is_nonnegative = is_nonnegative
    
    @property
    def is_specified(self) -> bool:
        """Return True if both initial and value are set, False otherwise."""
        return self.initial is not None and self.value is not None
    
    def copy_state_from(self, other: 'Quantity') -> None:
        """Copy state attributes (initial and value) from another quantity.
        
        Args:
            other: Quantity object to copy state from
        """
        self.initial = other.initial
        self.value = other.value
    
    def __call__(self) -> float:
        """Make Quantity callable to return its current value."""
        if self.value is None:
            raise ValueError(f"Quantity '{self.name}' has no value set")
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
        value: Optional[float] = None
    ) -> None:
        self.name = name
        self.value = value
    
    @property
    def is_specified(self) -> bool:
        """Return True if value is set, False otherwise."""
        return self.value is not None
    
    def copy_state_from(self, other: 'Parameter') -> None:
        """Copy state attribute (value) from another parameter.
        
        Args:
            other: Parameter object to copy state from
        """
        self.value = other.value
    
    def __call__(self) -> float:
        """Make Parameter callable to return its current value."""
        if self.value is None:
            raise ValueError(f"Parameter '{self.name}' has no value set")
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

    def add_quantity(self, name: str, initial: Optional[float] = None):
        q = Quantity(name, initial)
        self.quantities[name] = q
        return q

    def add_parameter(self, name: str, value: Optional[float] = None):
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

    def with_state(
        self,
        quantities: Optional[Dict[Union[str, Quantity], Union[Dict[str, Any], Quantity]]] = None,
        parameters: Optional[Dict[Union[str, Parameter], Union[Dict[str, Any], Parameter]]] = None,
    ) -> 'Model':
        """Create a copy of the model with specified quantity and parameter values.
        
        Args:
            quantities: Dictionary mapping quantity names or objects to state dicts or quantity objects.
                       State dicts can contain 'value' and/or 'initial' keys.
                       Quantity objects will have their 'value' and 'initial' attributes copied.
            parameters: Dictionary mapping parameter names or objects to state dicts or parameter objects.
                       State dicts can contain 'value' key.
                       Parameter objects will have their 'value' attribute copied.
        
        Returns:
            A new Model instance with the specified state values set.
        
        Example:
            model_with_state = model.with_state(
                quantities={"A": {"initial": 100, "value": 100}},
                parameters={"k": {"value": 0.1}}
            )
            # or using objects as values:
            model_with_state = model.with_state(
                quantities={A: another_A_quantity},
                parameters={k: another_k_parameter}
            )
        """
        # create a deep copy of the model
        new_model = copy.deepcopy(self)
        
        # helper to extract name from key (string or object)
        def _get_name(key: Union[str, Quantity, Parameter], type_name: str) -> str:
            if hasattr(key, 'name'):
                return key.name
            if isinstance(key, str):
                return key
            raise TypeError(f"{type_name} key must be str or {type_name}, got {type(key)}")
        
        # helper to update a collection with state values
        def _update_collection(
            collection: Dict[str, Any],
            updates: Dict[Union[str, Quantity, Parameter], Union[Dict[str, Any], Quantity, Parameter]],
            type_name: str,
            expected_obj_type: type
        ) -> None:
            for key, value in updates.items():
                name = _get_name(key, type_name)
                if name not in collection:
                    raise ValueError(f"{type_name} '{name}' not found in model")
                
                if isinstance(value, dict):
                    # update attributes from dict
                    obj = collection[name]
                    if "value" in value:
                        obj.value = value["value"]
                    if "initial" in value:
                        obj.initial = value["initial"]
                    # if only value is set and initial is none, set initial to value
                    if "value" in value and hasattr(obj, 'initial') and obj.initial is None:
                        obj.initial = value["value"]
                elif isinstance(value, expected_obj_type):
                    # copy state from new object to existing object to preserve references
                    obj = collection[name]
                    obj.copy_state_from(value)
                else:
                    raise TypeError(f"{type_name} value must be dict or {type_name}, got {type(value)}")
        
        # update quantities and parameters
        if quantities is not None:
            _update_collection(new_model.quantities, quantities, "quantity", Quantity)
        if parameters is not None:
            _update_collection(new_model.parameters, parameters, "parameter", Parameter)
        
        return new_model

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
            print(f"  {'Name':<15} {'Initial Value':<15} {'Specified':<10}")
            print(f"  {'-' * 15} {'-' * 15} {'-' * 10}")
            for name, qty in sorted(self.quantities.items()):
                initial_str = f"{qty.initial:.6g}" if qty.initial is not None else "None"
                specified_str = "Yes" if qty.is_specified else "No"
                print(f"  {name:<15} {initial_str:<15} {specified_str:<10}")
        else:
            print("  (none)")
        
        # parameters
        print(f"\nParameters ({len(self.parameters)}):")
        if self.parameters:
            print(f"  {'Name':<15} {'Value':<15} {'Specified':<10}")
            print(f"  {'-' * 15} {'-' * 15} {'-' * 10}")
            for name, param in sorted(self.parameters.items()):
                value_str = f"{param.value:.6g}" if param.value is not None else "None"
                specified_str = "Yes" if param.is_specified else "No"
                print(f"  {name:<15} {value_str:<15} {specified_str:<10}")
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
