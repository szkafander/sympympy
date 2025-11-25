class Parameter:
    def __init__(self, name, value=None, bounds=None, prior=None):
        self.name = name
        self.value = value
        self.bounds = bounds
        self.prior = prior
    
    def __eq__(self, other):
        if not isinstance(other, Parameter):
            return False
        return self.name == other.name
    
    def __hash__(self):
        return hash(self.name)
    
    def __repr__(self):
        return f"Parameter('{self.name}')"

