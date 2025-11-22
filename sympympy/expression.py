"""Expression class for building callable mathematical expressions."""
from typing import Union, Callable, Any


class Expression:
    """Represents a mathematical expression that can be evaluated as a callable."""
    
    def __init__(self, left: Any, op: str, right: Any):
        self.left = left
        self.op = op
        self.right = right
    
    def __repr__(self) -> str:
        """Return a symbolic representation of the expression."""
        # special case for unary minus (0 - x)
        if self.op == '-' and self._is_zero(self.left):
            return f"-{self._format_operand(self.right)}"
        
        left_str = self._format_operand(self.left)
        right_str = self._format_operand(self.right)
        
        # add parentheses for nested expressions if needed
        if isinstance(self.left, Expression) and not self._is_unary_minus(self.left):
            left_str = f"({left_str})"
        if isinstance(self.right, Expression) and not self._is_unary_minus(self.right):
            right_str = f"({right_str})"
        
        if self.op == '**':
            return f"{left_str} ** {right_str}"
        else:
            return f"{left_str} {self.op} {right_str}"
    
    def _format_operand(self, val: Any) -> str:
        """Format an operand for symbolic representation."""
        if isinstance(val, Expression):
            return repr(val)
        elif hasattr(val, 'name'):
            # quantity or parameter
            return val.name
        elif callable(val):
            # other callable (shouldn't happen in normal cases)
            return f"<callable:{type(val).__name__}>"
        else:
            # literal value
            if isinstance(val, float):
                # format floats nicely
                if val.is_integer():
                    return str(int(val))
                return f"{val:.6g}".rstrip('0').rstrip('.')
            return str(val)
    
    def _is_zero(self, val: Any) -> bool:
        """Check if a value is zero."""
        if isinstance(val, (int, float)):
            return val == 0
        return False
    
    def _is_unary_minus(self, expr: Any) -> bool:
        """Check if an expression is a unary minus."""
        return isinstance(expr, Expression) and expr.op == '-' and self._is_zero(expr.left)
    
    def __call__(self) -> float:
        """Evaluate the expression using current values."""
        left_val = self._eval(self.left)
        right_val = self._eval(self.right)
        
        if self.op == '+':
            return left_val + right_val
        elif self.op == '-':
            return left_val - right_val
        elif self.op == '*':
            return left_val * right_val
        elif self.op == '/':
            return left_val / right_val
        elif self.op == '**':
            return left_val ** right_val
        elif self.op == 'pow':
            return pow(left_val, right_val)
        else:
            raise ValueError(f"Unknown operator: {self.op}")
    
    def _eval(self, val: Any) -> float:
        """Evaluate a value, handling callables, objects with .value, and literals."""
        if callable(val):
            return val()
        elif hasattr(val, 'value'):
            return val.value
        else:
            return float(val)
    
    # unary operations
    def __neg__(self):
        """Unary minus: -expression"""
        return Expression(0, '-', self)
    
    def __pos__(self):
        """Unary plus: +expression"""
        return self
    
    # arithmetic operations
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

