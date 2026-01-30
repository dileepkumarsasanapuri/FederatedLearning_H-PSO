import flwr as fl
import numpy as np
import tensorflow as tf
import os
import time
from .data_preprocessing import load_edgeiiot, synthesize_small, preprocess,load_toniot
from .utils import build_knn_adj, make_client_partition
from .gnn_model import ClientGraphDataset, build_gat_model, save_model_weights_npz
from .explainability import gradient_saliency_graph, plot_node_importance,gradient_feature_importance

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

class FlowerGATClient(fl.client.NumPyClient):
    def __init__(self, cid, X_local, y_local, X_test, y_test, feature_names, n_classes, is_malicious=False):
        self.is_malicious = is_malicious
        self.cid = str(cid)
        self.X_local = X_local # (n_nodes_local, n_features)
        self.y_local = y_local
        self.X_test = X_test
        self.y_test = y_test
        self.feature_names = feature_names
        self.n_classes = n_classes

        # Build adjacency via kNN
        self.A_local = build_knn_adj(self.X_local, k=min(8, max(1, self.X_local.shape[0]-1)))
        self.dataset = ClientGraphDataset(self.X_local, self.A_local, self.y_local)
        print("ClientGraphDataset X shape:", self.dataset._X.shape)
        print("ClientGraphDataset A shape:", self.dataset._A.shape, "type:", type(self.dataset._A))
        try:
            print("ClientGraphDataset A sparsity:", self.dataset._A.nnz)
        except AttributeError:
            pass
        print("X_local type:", type(self.X_local), "shape:", self.X_local.shape)
        print("A_local type:", type(self.A_local), "shape:", self.A_local.shape)
        try:
            print("A_local nonzero:", self.A_local.nnz)
        except AttributeError:
            print("A_local nonzero: not sparse")
        self.model = build_gat_model(n_node_features=self.X_local.shape[1], n_classes=self.n_classes)
        self.model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        self.client_dir = os.path.join(RESULTS_DIR, f"client_{self.cid}")
        os.makedirs(self.client_dir, exist_ok=True)

        role = "MALICIOUS" if self.is_malicious else "HONEST"
        print(f"[CLIENT {self.cid}] Initialized ({role}): nodes={self.X_local.shape[0]}, features={self.X_local.shape[1]}")
        self.prev_weights = None

    def get_parameters(self,config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        # 1) Load global parameters
        if parameters is not None:
            self.model.set_weights(parameters)

        # 2) Read config from server (baseline + hyperparams)
        baseline = config.get("baseline", "ours").lower()
        local_epochs = int(config.get("local_epochs", 1))
        mu = float(config.get("fedprox_mu", 0.01))
        moon_lambda = float(config.get("moon_lambda", 1.0))

        print(
            f"[CLIENT {self.cid}] fit() with baseline={baseline}, "
            f"local_epochs={local_epochs}, mu={mu}, moon_lambda={moon_lambda}"
        )

        # 3) Prepare graph as before
        ds = ClientGraphDataset(self.X_local, self.A_local, self.y_local)
        graph = ds.read()[0]
        X, A, y = graph.x, graph.a, graph.y
        print("[fit] Training shapes X:", X.shape, "A:", A.shape, "y:", y.shape, "A type:", type(A))
        print("Label vector y shape before squeeze:", y.shape)
        y = np.asarray(y).flatten().astype("int32")
        print("Label vector y shape after squeeze:", y.shape)
        print("Client label shape received from dataset:", y.shape)
        print("Client label dtype:", y.dtype)
        print("Unique values:", np.unique(y))
        print("Final label shape for fit:", y.shape)
        print("Input X shape:", X.shape)
        print("Adjacency shape:", A.shape)

        row_idx, col_idx = A.nonzero()
        print("Max row/col in adjacency at fit:", np.max(row_idx), np.max(col_idx))
        assert X.shape[0] == A.shape[0] == A.shape[1] == y.shape[0], "Mismatched input shapes"
        assert np.max(row_idx) < X.shape[0], "Adjacency row OOB!"
        assert np.max(col_idx) < X.shape[0], "Adjacency col OOB!"
        assert X.shape[0] == A.shape[0] == A.shape[1], "Adjacency matrix shape mismatch"
        assert y.shape[0] == X.shape[0], "Label vector does not match node count"

        # Convert to tensors for custom training loops
        X_tf = tf.convert_to_tensor(X, dtype=tf.float32)
        if hasattr(A, "toarray"):
            A_tf = tf.convert_to_tensor(A.toarray(), dtype=tf.float32)
        else:
            A_tf = tf.convert_to_tensor(A, dtype=tf.float32)
        y_tf = tf.convert_to_tensor(y, dtype=tf.int32)

        optimizer = self.model.optimizer

        # 4) Baseline-specific local training
        if baseline == "fedprox":
            print(f"[CLIENT {self.cid}] Running FedProx local training")
            global_weights = [tf.convert_to_tensor(w) for w in parameters]

            for epoch in range(local_epochs):
                with tf.GradientTape() as tape:
                    logits = self.model([X_tf, A_tf], training=True)
                    ce = tf.keras.losses.sparse_categorical_crossentropy(y_tf, logits)
                    ce = tf.reduce_mean(ce)

                    # Proximal term: ||w - w_global||^2
                    prox_term = 0.0
                    for w_local, w_global in zip(self.model.trainable_weights, global_weights):
                        prox_term += tf.nn.l2_loss(w_local - w_global)

                    loss = ce + 0.5 * mu * prox_term

                grads = tape.gradient(loss, self.model.trainable_weights)
                optimizer.apply_gradients(zip(grads, self.model.trainable_weights))
                print(
                    f"[CLIENT {self.cid}] Epoch {epoch+1}/{local_epochs} "
                    f"FedProx loss={float(loss):.4f}, CE={float(ce):.4f}"
                )

        elif baseline == "moon":
            print(f"[CLIENT {self.cid}] Running MOON local training")

            global_model = build_gat_model(
                n_node_features=self.X_local.shape[1],
                n_classes=self.n_classes,
            )
            global_model.set_weights(parameters)
            global_model.trainable = False

            prev_model = None
            if self.prev_weights is not None:
                prev_model = build_gat_model(
                    n_node_features=self.X_local.shape[1],
                    n_classes=self.n_classes,
                )
                prev_model.set_weights(self.prev_weights)
                prev_model.trainable = False

            for epoch in range(local_epochs):
                with tf.GradientTape() as tape:
                    logits_local = self.model([X_tf, A_tf], training=True)
                    ce = tf.keras.losses.sparse_categorical_crossentropy(y_tf, logits_local)
                    ce = tf.reduce_mean(ce)

                    z_local = tf.nn.l2_normalize(logits_local, axis=1)
                    z_global = tf.nn.l2_normalize(
                        global_model([X_tf, A_tf], training=False), axis=1
                    )
                    pos_sim = tf.reduce_mean(tf.reduce_sum(z_local * z_global, axis=1))

                    if prev_model is not None:
                        z_prev = tf.nn.l2_normalize(
                            prev_model([X_tf, A_tf], training=False), axis=1
                        )
                        neg_sim = tf.reduce_mean(tf.reduce_sum(z_local * z_prev, axis=1))
                    else:
                        neg_sim = 0.0

                    contrastive = -pos_sim + neg_sim
                    loss = ce + moon_lambda * contrastive

                grads = tape.gradient(loss, self.model.trainable_weights)
                optimizer.apply_gradients(zip(grads, self.model.trainable_weights))
                print(
                    f"[CLIENT {self.cid}] Epoch {epoch+1}/{local_epochs} "
                    f"MOON loss={float(loss):.4f}, CE={float(ce):.4f}, "
                    f"pos={float(pos_sim):.4f}, neg={float(neg_sim):.4f}"
                )

            self.prev_weights = self.model.get_weights()

        else:
            # Default: your original full-graph Keras fit (FedAvg/ours/etc.)
            print(f"[CLIENT {self.cid}] Running standard Keras fit (baseline={baseline})")
            self.model.fit(
                [X, A],
                y,
                epochs=local_epochs,
                batch_size=X.shape[0],
                verbose=1,
            )

        # 5) Explainability (unchanged)
        try:
            round_id = config.get("round", "NA")

            node_imp = gradient_saliency_graph(
                self.model,
                self.X_local,
                self.A_local,
                target_class=None,
            )
            saliency_path = os.path.join(
                self.client_dir,
                f"saliency_round_{round_id}.png",
            )
            plot_node_importance(
                node_imp,
                out_path=saliency_path,
                title=f"Client {self.cid} node saliency (round {round_id})",
            )

            feat_imp = gradient_feature_importance(
                self.model,
                self.X_local,
                self.A_local,
                target_class=None,
            )

            if self.feature_names is not None and len(self.feature_names) == len(feat_imp):
                rows = list(zip(self.feature_names, feat_imp))
            else:
                rows = list(zip([f"f{i}" for i in range(len(feat_imp))], feat_imp))

            fi_path = os.path.join(
                self.client_dir,
                f"feature_importance_round_{round_id}.csv",
            )
            try:
                import csv
                os.makedirs(self.client_dir, exist_ok=True)
                with open(fi_path, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["feature", "importance"])
                    writer.writerows(rows)
                print(
                    f"[CLIENT {self.cid}] Saved feature importance for round {round_id} to {fi_path}"
                )
            except Exception as e_csv:
                print(f"[CLIENT {self.cid}] Failed to save feature importance CSV: {e_csv}")

            try:
                sorted_idx = np.argsort(feat_imp)[::-1]
                topk = min(5, len(sorted_idx))
                print(f"[CLIENT {self.cid}] Top-{topk} important features (round {round_id}):")
                for rank in range(topk):
                    fi = sorted_idx[rank]
                    fname = (
                        self.feature_names[fi]
                        if self.feature_names is not None and fi < len(self.feature_names)
                        else f"f{fi}"
                    )
                    print(f"   #{rank+1}: {fname} (score={feat_imp[fi]:.6f})")
            except Exception as e_log:
                print(f"[CLIENT {self.cid}] Failed to log top-k features: {e_log}")

        except Exception as e:
            print(f"[CLIENT {self.cid}] Explainability failed: {e}")

        # 6) Local metric
        preds = self.model.predict([X, A], batch_size=X.shape[0], verbose=0)
        y_pred = np.argmax(preds, axis=1)
        nodewise_accuracy = np.mean(y_pred == y)
        metrics = {"accuracy": float(nodewise_accuracy)}

        try:
            save_model_weights_npz(
                self.model,
                os.path.join(self.client_dir, f"model_round_{config.get('round','NA')}.npz"),
            )
        except Exception as e:
            print(f"[CLIENT {self.cid}] Save weights failed: {e}")

        return self.model.get_weights(), len(self.X_local), metrics

    def evaluate(self, parameters, config):
        if parameters is not None:
            self.model.set_weights(parameters)
        ds = ClientGraphDataset(self.X_local, self.A_local, self.y_local)
        graph = ds.read()[0]
        X, A, y = graph.x, graph.a, graph.y
        print("[evaluate] Eval shapes X:", X.shape, "A:", A.shape, "y:", y.shape, "A type:", type(A))
        loss = 0.0
        acc = 0.0
        auc = 0.0
        try:
            # CRITICAL FIX: Add batch_size for evaluation too
            res = self.model.evaluate([X, A], y, batch_size=X.shape[0], verbose=0)
            loss = float(res[0])
            acc = float(res[1]) if len(res) > 1 else 0.0
            auc = float(res[2]) if len(res) > 2 else 0.0
        except Exception as e:
            print(f"[CLIENT {self.cid}] Evaluate failed: {e}")
        return float(loss), len(self.X_local), {"accuracy": float(acc), "auc": float(auc)}
    
def poison_labels_binary(y):
        """
        Simple label-flip poisoning for binary labels 0/1.
        If labels are not strictly {0,1}, returns y unchanged.
        """
        vals = np.unique(y)
        if set(vals.tolist()) == {0, 1}:
            return 1 - y
        else:
            print("[POISON] Non-binary labels detected, skipping label flip.")
            return y
def apply_backdoor_trigger(X, y, trigger_frac=0.3, target_label=1):
    """
    Simple backdoor-style poisoning:
    - Select a fraction of local samples (trigger_frac)
    - Set one feature to an extreme 'trigger' value
    - Force their label to target_label
    """
    X = X.copy()
    y = y.copy()
    n = X.shape[0]
    if n == 0:
        return X, y

    n_poison = max(1, int(trigger_frac * n))
    idx = np.random.choice(n, n_poison, replace=False)

    feat_idx = 0  # use first feature as trigger for simplicity
    col = X[:, feat_idx]
    trigger_val = col.mean() + 5 * col.std() if col.std() > 0 else col.mean() + 10.0

    X[idx, feat_idx] = trigger_val
    y[idx] = target_label

    print(f"[POISON] Backdoor: poisoned {n_poison}/{n} samples on feature {feat_idx}, target_label={target_label}")
    return X, y

def start_client_process(
    cid,
    server_address="127.0.0.1:8080",
    total_clients=4,
    dataset="edgeiiot",
    is_malicious=False,
    attack_type="label_flip",
):

        # Choose dataset
    if dataset == "edgeiiot":
        df = load_edgeiiot()
    elif dataset == "ton_iot":
        df = load_toniot()
    else:
        print(f"[CLIENT {cid}] Unknown dataset '{dataset}', falling back to synthetic.")
        df = None

    if df is None:
        df = synthesize_small(n_samples=600, n_features=16)
        current_dataset = "synthetic"
    else:
        current_dataset = dataset

    print(f"[CLIENT {cid}] Using dataset = {current_dataset}, df.shape = {df.shape}")

    X_train, X_test, y_train, y_test, feature_names, scaler = preprocess(
        df,
        sample_frac=0.05,
        dataset=current_dataset,   # from previous step
    )

    # Use strong non-IID partition by default via Dirichlet
    parts = make_client_partition(
        X_train,
        y_train,
        n_clients=total_clients,
        split_strategy="dirichlet",
        rng_seed=42,
        dirichlet_alpha=0.3,   # smaller alpha → more skew (non-IID)
    )
# IMPORTANT: Only reference this client's partition
    X_local, y_local = parts[cid]
    print(f"Client {cid}: got X_local.shape={X_local.shape}, y_local.shape={y_local.shape}")

    if is_malicious and attack_type == "label_flip":
        print(f"[CLIENT {cid}] *** MALICIOUS *** Applying label-flip poisoning")
        y_local = poison_labels_binary(y_local)
    elif is_malicious and attack_type == "backdoor":
        print(f"[CLIENT {cid}] *** MALICIOUS *** Applying backdoor-style poisoning")
        X_local, y_local = apply_backdoor_trigger(X_local, y_local, trigger_frac=0.3, target_label=1)
    else:
        if is_malicious and attack_type == "none":
            print(f"[CLIENT {cid}] Marked malicious but attack_type='none' → no poisoning applied.")

    A_local = build_knn_adj(X_local, k=8)
    row_idx, col_idx = A_local.nonzero()
    print(f"Client {cid}: X_local.shape = {X_local.shape}, A_local.shape = {A_local.shape}")
    print(f"row_idx min/max: {np.min(row_idx)}, {np.max(row_idx)}")
    print(f"col_idx min/max: {np.min(col_idx)}, {np.max(col_idx)}")
    assert np.all(row_idx < X_local.shape[0]), (
        f"Row IDX OOB! Row has idx >= {X_local.shape[0]}"
    )
    assert np.all(col_idx < X_local.shape[0]), (
        f"Col IDX OOB! Col has idx >= {X_local.shape[0]}"
    )

    if X_local.shape[0] < 3:
        X_local = np.tile(X_local, (3, 1))
        y_local = np.tile(y_local, 3)
        A_local = build_knn_adj(X_local, k=8)  # MUST rebuild after tiling

    client = FlowerGATClient(
        cid,
        X_local,
        y_local,
        X_test,
        y_test,
        feature_names,
        n_classes=max(2, len(np.unique(np.concatenate([y_train, y_test])))),
        is_malicious=is_malicious,   # NEW
    )

    fl.client.start_client(client=client.to_client(), server_address=server_address)
    print(f"[CLIENT {cid}] Flower client started, connected to server at {server_address}")