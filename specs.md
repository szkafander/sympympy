# sympympy

## Purpose
Provide intuitive and user-friendly tools for:
1. Defining mechanistic models.
2. Parametrizing mechanistic models.
3. Generating synthetic data based on the models.
4. Fitting parameters of the models to experimental or synthetic data.
5. Visualizing and interpreting the results.

## Package structure
The package contains the following submodules:

1. Model
2. Experiment
3. Data generation
4. Fitting
5. Interpretation

### Folder structure
The package is organized in the following folder structure:

- sympympy
    - model
        - `model.py`
        - `quantity.py`
        - `parameter.py`
        - `transport.py`
    - solvers
        - `scipy.py`
    - fitting
        - `scipy.py`
        - `emcee.py`
    - experiment
        - `run.py`
        - `experiment.py`
    - data
        - `generation.py`

## Content of module files
The following is the content and purpose of the .py files:

- `model.py`: Contains the `Model` class. A `Model` object provides a method to generate an appropriate ODE method that is passed to solvers. A `Model` object is a symbolic, somewhat abstract definition of a mechanistic model. The `Model` has `quantities` (state variables that are tracked over time) and `parameters` (constants). The `Model` can be defined by `transports` (a collection of pre-defined or user-defined mechanisms that reference Quantities, Parameters or time) or by providing the ODE method directly (which can still reference Quantities and Parameters). The ODE method of the `Model` compiles `Transport`s into a method (if provided) or uses the user-provided ODE method if `Transport`s are not provided.
- `quantity.py`: Contains the `Quantity` class. Quantities are continuous state variables that are tracked (solved for) over time. A `Model` can have an arbitrary number of them. `Quantity` objects are optionally non-negative to enforce them being non-negative (i.e., mass). `Quantity` has `name` and optional `value`, `initial_value` and `non_negative` attributes.
- `parameter.py`: Contains the `Parameter` class. Parameters are constants. Their value does not change over time. They can be fitted against synthetic or experimental data. `Parameters` have `name` and optional `value`, `bounds` and `prior` attributes. 
- `transport.py`: Contains the `Transport` class. A `Transport` object defines a mechanism that "transports" one `Quantity` into another, or into an unknown, untracked quantity. `Transports` have `source`, `rate` and optional `target` attributes. `transport.py` provides frequently used `Transports`:
    - nth-order reactions
    - mixed-order reactions
    - degradation/loss terms
    - polynomial and exponential time-dependent terms
- `solvers/scipy.py`: Methods to solve `Model`s using scipy's `odeint` method.
- `fitting/scipy.py`: Methods to fit `Parameter`s using scipy's `minimize` method.
- `fitting/emcee.py`: Methods to fit `Parameter`s using `emcee`'s `EnsembleSampler`.
- `run.py`: Contains the `Run` class. A `Run` class holds a single, length `n` time array, an array that has the sampled time points. It doesn't have to be regular intervals. It also holds any number of `observation`s, each is a length `n` array of observed quantities at that time point. `Run` also has arbitrary `metadata` and `conditions`. `conditions` contains initial values for matching `Quantities`, potential known `Parameter` values, or unknown, experiment-specific `Parameter`s (e.g., fittable detection limits).
- `experiment.py`: Contains the `Experiment` class. An `Experiment` holds any number of `Run`s. It additionally holds its own `metadata`.
- `generation.py`: Contains synthetic data generation methods. It should allow for easily specifying initial `Quantity` values, `Parameter` values; or ranges or distributions these for randomized runs; or lists of these for user-specified runs. The method returns an `Experiment` or the raw data as a collection of numpy arrays. It should be able to simulate measurement noise, detection limits, missing values, etc. It should be able to apply an arbitrary function on the simulated model outputs (e.g., instrument non-linearity).

## Examples
The following examples show typical use. This is not the complete API; see above for more details.

```
# define a model by predefined Transport
# this should describe a system where
# dA/dt = -k * A**2
# dB/dt = k * A**2

from sympympy import Model, Parameter, Quantity, Transport

model = Model()
A = model.add_quantity("A")
B = model.add_quantity("B")
k = model.add_parameter("k")
r = model.add_transport(Transport.get_predefined("nthorder", order=2, source=A, target=B))
```

```
# the same but with different syntax
# define a model by predefined Transport
# this should describe a system where
# dA/dt = -k * A**2
# dB/dt = k * A**2

from sympympy import Model, Parameter, Quantity, Transport

model = Model(
    quantities=[Quantity("A"), Quantity("B")],
    parameters=[Parameter("K)],
    transports=[Transport.get_predefined(
        "nthorder",
        order=2,
        source=Quantity("A"),
        target=Quantity("B")
    )]
)

# note that Quantities and Parameters are the same (identical, equal) if their names are equal
```

```
# define a model by predefined Transport
# this should describe a system where
# dA/dt = -k * A * B
# dB/dt = 0 (no change since no target for Transport)

from sympympy import Model, Parameter, Quantity, Transport

model = Model()
A = model.add_quantity("A")
B = model.add_quantity("B")
k = model.add_parameter("k")
r = model.add_transport(Transport.get_predefined("nthorder", order=1, source=[A, B]))
```

```
# define a model by ODE method
# this should describe a system where
# dA/dt = -k * A
# dB/dt = k * A

from sympympy import Model, Parameter, Quantity

model = Model()
A = model.add_quantity("A")
B = model.add_quantity("B")
k = model.add_parameter("k")

def ode_method(model):
    return [-model.parameters["k"] * model.quantities["A"], model.parameters["k"] * model.quantities["A"]]

r = model.ode_method = ode_method

# note that model.quantities, model.parameters and model.transports are dicts with names as keys so it's easier for the user to refer to them
```

```
# solve a model

import matplotlib.pyplot as plt
from sympympy import Model, Parameter, Quantity, Transport

model = Model()
A = model.add_quantity("A")
B = model.add_quantity("B")
k = model.add_parameter("k")
r = model.add_transport(Transport.get_predefined("nthorder", order=2, source=A, target=B))

solution = model.simulate(t_span=[0, 10])
plt.plot(solution.t, solution.quantities["A"])
plt.plot(solution.t, solution.quantities["B"])
```

```
# generate data

from sympympy import Model, Parameter, Quantity, Transport

model = Model()
A = model.add_quantity("A")
B = model.add_quantity("B")
k = model.add_parameter("k")
r = model.add_transport(Transport.get_predefined("nthorder", order=2, source=A, target=B))

# fill in with generate_data arguments for speccing out runs
synthetic_experiment = model.generate_data(...)
experiment.plot()
```

```
# fitting parameters

from sympympy import Model, Parameter, Quantity, Transport

model = Model()
A = model.add_quantity("A")
B = model.add_quantity("B")
k = model.add_parameter("k")
r = model.add_transport(Transport.get_predefined("nthorder", order=2, source=A, target=B))

result = model.fit(experiment, parameters=["k"])
```
