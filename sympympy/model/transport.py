class Transport:
    def __init__(self, source, rate, target=None):
        self.source = source
        self.rate = rate
        self.target = target
    
    def _eval_rate(self):
        if callable(self.rate):
            return self.rate()
        elif hasattr(self.rate, 'value'):
            return self.rate.value if self.rate.value is not None else 0.0
        else:
            return float(self.rate) if self.rate is not None else 0.0
    
    @staticmethod
    def get_predefined(transport_type, **kwargs):
        if transport_type == "nthorder":
            order = kwargs.get("order", 1)
            source = kwargs.get("source")
            target = kwargs.get("target")
            rate_param = kwargs.get("rate", 1.0)
            
            if isinstance(source, list):
                sources = source
            else:
                sources = [source]
            
            def make_rate_func(sources_list, order_val, rate_val):
                def rate_func():
                    if hasattr(rate_val, 'value'):
                        rate = rate_val.value if rate_val.value is not None else 1.0
                    else:
                        rate = float(rate_val) if rate_val is not None else 1.0
                    
                    result = rate
                    for s in sources_list:
                        val = s.value if s.value is not None else 0.0
                        result = result * val
                    if order_val > 1:
                        result = result ** order_val
                    return result
                return rate_func
            
            rate_func = make_rate_func(sources, order, rate_param)
            return Transport(source=sources, rate=rate_func, target=target)
        
        elif transport_type == "mixedorder":
            pass
        
        elif transport_type == "degradation":
            pass
        
        elif transport_type == "polynomial":
            pass
        
        elif transport_type == "exponential":
            pass
        
        else:
            raise ValueError(f"Unknown transport type: {transport_type}")

