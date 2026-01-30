import numpy as np

class Particle:
    def __init__(self, dim, bounds=(0.0,1.0)):
        self.position = np.random.uniform(bounds[0], bounds[1], size=dim)
        self.velocity = np.zeros(dim)
        self.best_pos = self.position.copy()
        self.best_score = np.inf

class PSO:
    def __init__(self, dim, n_particles=12, bounds=(0.0,1.0), w=0.5, c1=1.0, c2=1.0):
        self.dim = dim
        self.particles = [Particle(dim, bounds) for _ in range(n_particles)]
        self.global_best = np.random.uniform(bounds[0], bounds[1], size=dim)
        self.global_score = np.inf
        self.w, self.c1, self.c2 = w, c1, c2
        self.bounds = bounds

    def optimize(self, objective_fn, iters=10):
        """
        objective_fn: function(position_vector) -> score (lower better)
        """
        for _ in range(iters):
            for p in self.particles:
                score = objective_fn(p.position)
                if score < p.best_score:
                    p.best_score = score
                    p.best_pos = p.position.copy()
                if score < self.global_score:
                    self.global_score = score
                    self.global_best = p.position.copy()
            for p in self.particles:
                r1 = np.random.rand(self.dim)
                r2 = np.random.rand(self.dim)
                p.velocity = self.w*p.velocity + self.c1*r1*(p.best_pos - p.position) + self.c2*r2*(self.global_best - p.position)
                p.position = p.position + p.velocity
                p.position = np.clip(p.position, self.bounds[0], self.bounds[1])
        return self.global_best, self.global_score

def normalize_weights(w):
    w = np.clip(w, 1e-8, None)
    return w / np.sum(w)
