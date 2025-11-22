"""Bayesian parameter fitting for Models using PyMC or Pyro.

This module provides integration with PyMC and Pyro for Bayesian parameter estimation.
The Model class needs to be made differentiable to work with these frameworks.

Current Status:
- Model is NOT differentiable (uses plain Python floats and scipy ODE solver)
- Need to implement tensor-based Expression evaluation
- Need to use differentiable ODE solvers

Approach for PyMC:
1. Create a PyMC-compatible Model class that uses PyTensor tensors
2. Replace Expression._eval to work with PyTensor operations
3. Use pymc.ode.DifferentialEquation or similar for ODE solving
4. Parameters become PyMC random variables

Approach for Pyro:
1. Create a Pyro-compatible Model class that uses PyTorch tensors
2. Replace Expression._eval to work with PyTorch operations
3. Use torchdiffeq or similar for ODE solving
4. Parameters become PyTorch parameters

Alternative: JAX-based approach
- Use JAX arrays and operations
- Use jax.experimental.ode or diffrax for ODE solving
- Can be used with both PyMC (via JAX backend) and Pyro (via JAX backend)
"""

# TODO: Implement differentiable Model variants
# - ModelPyMC: Uses PyTensor/Aesara
# - ModelPyro: Uses PyTorch
# - ModelJAX: Uses JAX (can work with both PyMC and Pyro)

