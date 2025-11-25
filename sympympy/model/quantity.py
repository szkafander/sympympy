class Quantity:
    def __init__(self, name, value=None, initial_value=None, non_negative=False):
        self.name = name
        self.value = value
        self.initial_value = initial_value
        self.non_negative = non_negative
    
    def __eq__(self, other):
        if not isinstance(other, Quantity):
            return False
        return self.name == other.name
    
    def __hash__(self):
        return hash(self.name)
    
    def __repr__(self):
        return f"Quantity('{self.name}')"

