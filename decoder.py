import numpy as np

class BPDecoder:
    def __init__(self, ldpc_code, p, max_iters=50):
        self.H = ldpc_code.H
        self.p = p
        self.max_iters = max_iters

    def decode(self, syndrome, y):
        H = self.H
        p = self.p
        m, n = H.shape
        eps = 1e-12

        llr0 = np.log((1 - p + eps) / (p + eps))
        Lch = np.where(y == 0, llr0, -llr0)

        q = np.zeros((m, n))
        r = np.zeros((m, n))
        q[:] = Lch

        for _ in range(self.max_iters):
            # Check node update (sum-product, syndrome-aware)
            for i in range(m):
                idx = np.where(H[i] == 1)[0]
                if len(idx) == 0:
                    continue
                for j in idx:
                    prod = 1.0
                    for k in idx:
                        if k != j:
                            prod *= np.tanh(q[i, k] / 2)
                    sign = (-1) ** int(syndrome[i])
                    r[i, j] = sign * 2 * np.arctanh(np.clip(prod, -1 + eps, 1 - eps))

            # Variable node update
            for j in range(n):
                idx = np.where(H[:, j] == 1)[0]
                for i in idx:
                    q[i, j] = Lch[j] + np.sum(r[idx[idx != i], j])

            # Posterior decision
            L_post = Lch + np.sum(r, axis=0)
            x_hat = (L_post < 0).astype(int)

            if np.all((H @ x_hat) % 2 == syndrome):
                return x_hat, True

        return x_hat, False
