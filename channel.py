import numpy as np

class BSCSource:
    def __init__(self, p):
        self.p = p

    def sample(self, x):
        z = (np.random.rand(len(x)) < self.p).astype(int)
        return x ^ z
