import numpy as np
from scipy.spatial.distance import cdist
import networkx as nx

# utils.py
from sklearn.neighbors import NearestNeighbors
import numpy as np
from scipy.sparse import lil_matrix

def build_knn_adj(features, k=8):
    n_samples = features.shape[0]
    k = min(k, max(1, n_samples - 1))  # No self-loops, k < n_samples
    nbrs = NearestNeighbors(n_neighbors=k, algorithm="auto", metric="euclidean").fit(features)
    distances, indices = nbrs.kneighbors(features)

    # Clamp indices: must be in [0, n_samples-1]
    indices = np.clip(indices, 0, n_samples-1)

    adj = lil_matrix((n_samples, n_samples), dtype=np.float32)
    for i in range(n_samples):
        for idx in indices[i]:
            if 0 <= idx < n_samples:
                adj[i, idx] = 1
    adj = adj.maximum(adj.T)  # symmetric

    # Debugging print
    row_idx, col_idx = adj.nonzero()
    max_row = row_idx.max() if row_idx.size > 0 else -1
    max_col = col_idx.max() if col_idx.size > 0 else -1
    print(f"[UTILS] Adjacency indices: row max {max_row}, col max {max_col}, n_samples {n_samples}")
    assert np.all(row_idx < n_samples), "Row IDX OOB!"
    assert np.all(col_idx < n_samples), "Col IDX OOB!"

    csr_adj = adj.tocsr()
    return csr_adj


def adj_to_edge_index(A):
    rows, cols = np.where(A > 0)
    return np.vstack([rows, cols]).astype(np.int64)

def make_client_partition(
    X,
    y,
    n_clients=4,
    split_strategy="random",
    rng_seed=42,
    dirichlet_alpha=0.3,
):
    """
    Partition dataset into n_clients; returns list of (X_local, y_local)

    split_strategy:
        - "random"    : almost IID, equal random chunks
        - "shards"    : contiguous shards (can be semi-non-IID)
        - "dirichlet" : strongly non-IID label distribution using Dirichlet(alpha)
    """
    np.random.seed(rng_seed)
    n = X.shape[0]
    parts = []

    if split_strategy == "shards":
        shard_size = n // n_clients
        for i in range(n_clients):
            s = i * shard_size
            e = s + shard_size if i < n_clients - 1 else n
            parts.append((X[s:e], y[s:e]))
        return parts

    if split_strategy == "random":
        idx = np.random.permutation(n)
        sizes = [n // n_clients] * n_clients
        for i in range(n % n_clients):
            sizes[i] += 1
        start = 0
        for sz in sizes:
            sel = idx[start:start + sz]
            parts.append((X[sel], y[sel]))
            start += sz
        return parts

    # --------- NEW: Dirichlet non-IID split ---------
    if split_strategy == "dirichlet":
        print(f"[PARTITION] Using Dirichlet split: alpha={dirichlet_alpha}, n_clients={n_clients}")
        classes = np.unique(y)
        n_classes = len(classes)

        # For each class, collect indices
        class_indices = {c: np.where(y == c)[0] for c in classes}
        for c in classes:
            np.random.shuffle(class_indices[c])

        client_indices = [[] for _ in range(n_clients)]

        # For each class, draw Dirichlet proportions and allocate indices
        for c in classes:
            idx_c = class_indices[c]
            n_c = len(idx_c)
            if n_c == 0:
                continue

            # Dirichlet over clients
            proportions = np.random.dirichlet(alpha=[dirichlet_alpha] * n_clients)
            # Convert proportions to counts
            counts = (proportions * n_c).astype(int)

            # Fix rounding: ensure total = n_c
            diff = n_c - counts.sum()
            for _ in range(abs(diff)):
                j = np.random.randint(0, n_clients)
                counts[j] += np.sign(diff)

            assert counts.sum() == n_c

            start = 0
            for client_id in range(n_clients):
                c_sz = counts[client_id]
                if c_sz <= 0:
                    continue
                sel = idx_c[start:start + c_sz]
                start += c_sz
                client_indices[client_id].extend(sel.tolist())

        # Build final parts
        parts = []
        for cid in range(n_clients):
            idx_list = np.array(client_indices[cid], dtype=int)
            if idx_list.size == 0:
                # To avoid completely empty client: sample 1 random point
                idx_list = np.random.choice(np.arange(n), size=1, replace=False)
            parts.append((X[idx_list], y[idx_list]))
            print(f"[PARTITION] Client {cid}: samples={idx_list.size}, class_dist={np.bincount(y[idx_list])}")

        return parts

    # Default fallback
    raise ValueError(f"Unknown split_strategy='{split_strategy}'")
