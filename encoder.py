class SyndromeEncoder:
    def __init__(self, ldpc_code):
        self.H = ldpc_code.H

    def encode(self, x):
        return (self.H @ x) % 2
