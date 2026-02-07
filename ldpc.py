import numpy as np
from collections import deque

class LDPCCode:
    def __init__(self, n, m, dv=3, seed=None):
        self.n = n
        self.m = m
        self.dv = dv
        self.rng = np.random.default_rng(seed)
        self.H = self._generate_H_peg()

    def _generate_H_peg(self):
        H = np.zeros((self.m, self.n), dtype=int)

        # adjacency lists
        var_to_checks = [[] for _ in range(self.n)]
        check_to_vars = [[] for _ in range(self.m)]

        def bfs_distance(start_var, target_check):
            """Compute shortest path length between variable and check node in Tanner graph."""
            visited_vars = set([start_var])
            visited_checks = set()
            queue = deque([(start_var, 0, 'var')])

            while queue:
                node, dist, typ = queue.popleft()
                if typ == 'var':
                    for chk in var_to_checks[node]:
                        if chk == target_check:
                            return dist + 1
                        if chk not in visited_checks:
                            visited_checks.add(chk)
                            queue.append((chk, dist + 1, 'check'))
                else:  # check node
                    for v in check_to_vars[node]:
                        if v not in visited_vars:
                            visited_vars.add(v)
                            queue.append((v, dist + 1, 'var'))
            return np.inf

        for j in range(self.n):
            for _ in range(self.dv):
                # choose check node that maximizes distance
                distances = [bfs_distance(j, i) for i in range(self.m)]
                max_dist = np.max(distances)
                candidates = [i for i, d in enumerate(distances) if d == max_dist]
                chosen = self.rng.choice(candidates)

                # add edge
                H[chosen, j] = 1
                var_to_checks[j].append(chosen)
                check_to_vars[chosen].append(j)

        return H % 2
