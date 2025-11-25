from .run import Run


class Experiment:
    def __init__(self, runs=None, metadata=None):
        self.runs = runs if runs is not None else []
        self.metadata = metadata if metadata is not None else {}
    
    def add_run(self, run):
        self.runs.append(run)
        return run
    
    def plot(self):
        import matplotlib.pyplot as plt
        
        for run in self.runs:
            for obs_name, obs_values in run.observations.items():
                plt.plot(run.t, obs_values, label=obs_name)
        
        plt.xlabel("Time")
        plt.ylabel("Value")
        plt.legend()
        plt.show()

