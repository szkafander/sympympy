"""Backend abstraction for Expression evaluation.

This module provides a backend abstraction layer that allows Expression
to work with different computational backends (NumPy, PyTensor, JAX, PyTorch).
"""
from abc import ABC, abstractmethod
from typing import Any
import numpy as np


class Backend(ABC):
    """Abstract base class for computational backends."""
    
    @abstractmethod
    def to_tensor(self, value: Any) -> Any:
        """Convert a value to a backend tensor."""
        pass
    
    @abstractmethod
    def add(self, a: Any, b: Any) -> Any:
        """Add two tensors: a + b"""
        pass
    
    @abstractmethod
    def mul(self, a: Any, b: Any) -> Any:
        """Multiply two tensors: a * b"""
        pass
    
    @abstractmethod
    def sub(self, a: Any, b: Any) -> Any:
        """Subtract two tensors: a - b"""
        pass
    
    @abstractmethod
    def div(self, a: Any, b: Any) -> Any:
        """Divide two tensors: a / b"""
        pass
    
    @abstractmethod
    def pow(self, a: Any, b: Any) -> Any:
        """Power operation: a ** b"""
        pass
    
    @abstractmethod
    def neg(self, a: Any) -> Any:
        """Negate a tensor: -a"""
        pass


class NumPyBackend(Backend):
    """NumPy backend - current default behavior."""
    
    def to_tensor(self, value: Any) -> Any:
        """Convert to numpy array."""
        if isinstance(value, np.ndarray):
            return value
        return np.array(value, dtype=float)
    
    def add(self, a: Any, b: Any) -> Any:
        return np.add(a, b)
    
    def mul(self, a: Any, b: Any) -> Any:
        return np.multiply(a, b)
    
    def sub(self, a: Any, b: Any) -> Any:
        return np.subtract(a, b)
    
    def div(self, a: Any, b: Any) -> Any:
        return np.divide(a, b)
    
    def pow(self, a: Any, b: Any) -> Any:
        return np.power(a, b)
    
    def neg(self, a: Any) -> Any:
        return np.negative(a)


# Placeholder for future backends
class PyTensorBackend(Backend):
    """PyTensor backend for PyMC integration.
    
    TODO: Implement when PyMC integration is needed.
    Requires: import pytensor.tensor as pt
    """
    
    def to_tensor(self, value: Any) -> Any:
        raise NotImplementedError("PyTensorBackend not yet implemented")
    
    def add(self, a: Any, b: Any) -> Any:
        raise NotImplementedError("PyTensorBackend not yet implemented")
    
    def mul(self, a: Any, b: Any) -> Any:
        raise NotImplementedError("PyTensorBackend not yet implemented")
    
    def sub(self, a: Any, b: Any) -> Any:
        raise NotImplementedError("PyTensorBackend not yet implemented")
    
    def div(self, a: Any, b: Any) -> Any:
        raise NotImplementedError("PyTensorBackend not yet implemented")
    
    def pow(self, a: Any, b: Any) -> Any:
        raise NotImplementedError("PyTensorBackend not yet implemented")
    
    def neg(self, a: Any) -> Any:
        raise NotImplementedError("PyTensorBackend not yet implemented")


class JAXBackend(Backend):
    """JAX backend for JAX-based differentiation.
    
    TODO: Implement when JAX integration is needed.
    Requires: import jax.numpy as jnp
    """
    
    def to_tensor(self, value: Any) -> Any:
        raise NotImplementedError("JAXBackend not yet implemented")
    
    def add(self, a: Any, b: Any) -> Any:
        raise NotImplementedError("JAXBackend not yet implemented")
    
    def mul(self, a: Any, b: Any) -> Any:
        raise NotImplementedError("JAXBackend not yet implemented")
    
    def sub(self, a: Any, b: Any) -> Any:
        raise NotImplementedError("JAXBackend not yet implemented")
    
    def div(self, a: Any, b: Any) -> Any:
        raise NotImplementedError("JAXBackend not yet implemented")
    
    def pow(self, a: Any, b: Any) -> Any:
        raise NotImplementedError("JAXBackend not yet implemented")
    
    def neg(self, a: Any) -> Any:
        raise NotImplementedError("JAXBackend not yet implemented")


class PyTorchBackend(Backend):
    """PyTorch backend for Pyro integration.
    
    This backend enables automatic differentiation and integration with Pyro
    for Bayesian parameter fitting.
    
    Requires: import torch
    """
    
    def __init__(self, requires_grad: bool = True, dtype: Any = None):
        """Initialize PyTorch backend.
        
        Args:
            requires_grad: Whether tensors should track gradients (default: True)
            dtype: PyTorch dtype (default: torch.float32)
        """
        try:
            import torch
        except ImportError:
            raise ImportError(
                "PyTorch is required for PyTorchBackend. "
                "Install with: pip install torch"
            )
        self.torch = torch
        self.requires_grad = requires_grad
        self.dtype = dtype if dtype is not None else torch.float32
    
    def to_tensor(self, value: Any) -> Any:
        """Convert value to PyTorch tensor with gradient tracking."""
        if isinstance(value, self.torch.Tensor):
            # If already a tensor, ensure it has the right properties
            if value.requires_grad != self.requires_grad:
                value = value.detach().requires_grad_(self.requires_grad)
            return value
        return self.torch.tensor(
            value,
            dtype=self.dtype,
            requires_grad=self.requires_grad
        )
    
    def add(self, a: Any, b: Any) -> Any:
        """Add two PyTorch tensors: a + b"""
        return self.torch.add(a, b)
    
    def mul(self, a: Any, b: Any) -> Any:
        """Multiply two PyTorch tensors: a * b"""
        return self.torch.mul(a, b)
    
    def sub(self, a: Any, b: Any) -> Any:
        """Subtract two PyTorch tensors: a - b"""
        return self.torch.sub(a, b)
    
    def div(self, a: Any, b: Any) -> Any:
        """Divide two PyTorch tensors: a / b"""
        return self.torch.div(a, b)
    
    def pow(self, a: Any, b: Any) -> Any:
        """Power operation: a ** b"""
        return self.torch.pow(a, b)
    
    def neg(self, a: Any) -> Any:
        """Negate a PyTorch tensor: -a"""
        return self.torch.neg(a)


# Default backend
_default_backend = NumPyBackend()


def get_default_backend() -> Backend:
    """Get the default backend."""
    return _default_backend


def set_default_backend(backend: Backend) -> None:
    """Set the default backend."""
    global _default_backend
    _default_backend = backend

