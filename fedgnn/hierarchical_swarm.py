from .pso_optimizer import PSO, normalize_weights
import numpy as np

def flat_optimize_by_metrics(client_metrics, iters=10, n_particles=12):
    """
    Flat PSO over all clients (no grouping).
    client_metrics: list of floats (e.g., AUCs), len = num_clients.
    Objective: maximize weighted AUC (via minimizing negative).
    """
    num_clients = len(client_metrics)
    aucs = np.array(client_metrics, dtype=float)

    def obj_flat(wvec):
        # Normalize weights
        if np.sum(wvec) <= 0:
            wnorm = np.ones_like(wvec) / len(wvec)
        else:
            wnorm = wvec / np.sum(wvec)

        score = -float(np.dot(wnorm, aucs))
        # small regularization towards uniform
        score += 0.05 * float(((wnorm - 1.0 / len(wnorm)) ** 2).sum())
        return score

    pso = PSO(dim=num_clients, n_particles=n_particles)
    best_w, best_score = pso.optimize(obj_flat, iters=iters)

    # Normalize and return
    w = normalize_weights(best_w)
    return w

def hierarchical_optimize_by_metrics(client_metrics, group_count=2, group_iters=8, meta_iters=6):
    """
    client_metrics: list of floats (e.g., client validation AUCs), length = number of candidate clients
    We want to produce a weight vector w (len clients) that maximizes weighted AUC = sum(w_i * auc_i)
    PSO is minimizing an objective; we set objective = -sum(w_i * auc_i) + reg
    We'll group clients into `group_count` sub-swarms, perform group-level pso, then combine.
    """
    num_clients = len(client_metrics)
    # partition indices into groups
    base = num_clients // group_count
    sizes = [base]*group_count
    for i in range(num_clients % group_count):
        sizes[i] += 1
    idx = 0
    group_weights = []
    for gsize in sizes:
        indices = list(range(idx, idx+gsize))
        idx += gsize
        def obj_group(wvec):
            # wvec: weights for indices
            # compute negative weighted AUC for these indices, but normalized inside group
            if np.sum(wvec) <= 0:
                wnorm = np.ones_like(wvec)/len(wvec)
            else:
                wnorm = wvec/np.sum(wvec)
            aucs = np.array([client_metrics[i] for i in indices])
            score = -float(np.dot(wnorm, aucs))
            # add small regularization towards uniform
            score += 0.05 * float(((wnorm - 1.0/len(wnorm))**2).sum())
            return score
        pso = PSO(dim=gsize, n_particles=10)
        best_w, best_score = pso.optimize(obj_group, iters=group_iters)
        group_weights.append((indices, best_w))
    # assemble global vector
    global_vec = np.zeros(num_clients)
    for indices, w in group_weights:
        wnorm = normalize_weights(w)
        for i, idx in enumerate(indices):
            global_vec[idx] = wnorm[i]
    # final normalization
    if global_vec.sum() <= 0:
        global_vec = np.ones(num_clients)/num_clients
    else:
        global_vec = normalize_weights(global_vec)
    return global_vec
