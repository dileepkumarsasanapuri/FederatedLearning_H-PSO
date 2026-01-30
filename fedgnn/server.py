# fedgnn/server.py
import flwr as fl
import numpy as np
import time
import os
import csv
from typing import List, Tuple
from flwr.server import ServerConfig

from .dynamic_manager import DynamicClientManager
from .hierarchical_swarm import hierarchical_optimize_by_metrics,flat_optimize_by_metrics
from .rl_adapter import PolicyNet
from .pso_optimizer import normalize_weights

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
CHECKPOINT_DIR = os.path.join(RESULTS_DIR, "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
METRICS_CSV = os.path.join(RESULTS_DIR, "training_metrics.csv")

class FedGNNStrategy(fl.server.strategy.FedAvg):
    def __init__(
        self,
        dynamic_manager,
        rl_policy=None,
        use_pso=True,
        fraction_fit=0.5,
        min_fit_clients=1,
        min_available_clients=1,
        baseline_mode="ours",
        momentum_beta=0.9,
        pso_mode="hier",
        local_epochs=1,
        fedprox_mu=0.01,
        moon_lambda=1.0,
    ):
        super().__init__(
            fraction_fit=fraction_fit,
            min_fit_clients=min_fit_clients,
            min_available_clients=min_available_clients,
            on_fit_config_fn=self._fit_config_fn,  # NEW
        )
        self.dynamic_manager = dynamic_manager
        self.rl_policy = rl_policy
        self.use_pso = use_pso
        self.baseline_mode = baseline_mode  # "ours", "fedavg", "fedavgm", "fedprox", "moon"
        self.momentum_beta = momentum_beta
        self.prev_global_params = None  # for FedAvgM
        self.pso_mode = pso_mode
        self.round = 0

        # NEW: client-side config
        self.local_epochs = local_epochs
        self.fedprox_mu = fedprox_mu
        self.moon_lambda = moon_lambda

        # RL buffers
        self.episode_states = []
        self.episode_actions = []
        self.episode_rewards = []
        self.prev_global_auc = 0.0
        self.client_id_map = {}
        self.next_int_id = 0

    def _fit_config_fn(self, server_round: int):
        """
        Config dict sent to each client in `fit`.
        """
        cfg = {
            "round": server_round,
            "local_epochs": self.local_epochs,
            "baseline": self.baseline_mode,
        }
        if self.baseline_mode == "fedprox":
            cfg["fedprox_mu"] = self.fedprox_mu
        if self.baseline_mode == "moon":
            cfg["moon_lambda"] = self.moon_lambda
        return cfg

    def _get_int_cid(self, cid_str):
        """Convert string CID to integer for internal use"""
        if cid_str not in self.client_id_map:
            self.client_id_map[cid_str] = self.next_int_id
            self.next_int_id += 1
        return self.client_id_map[cid_str]

    def sample(self, server_round: int, clients, num_clients, min_num_clients):
        """
        Override sampling to incorporate dynamic manager + RL policy suggestions.
        clients: list of client proxies (with .cid)
        """
        self.round = server_round
        available = [c for c in clients]
        # Convert string CIDs to integers for dynamic manager
        available_int_cids = [self._get_int_cid(c.cid) for c in available]
        active = self.dynamic_manager.get_active_clients()
        # prefer intersection of available and active
        preferred = [c for c in available if self._get_int_cid(c.cid) in active]
        if len(preferred) == 0:
            preferred = available
        # RL decision
        if self.rl_policy is not None:
            # state = vector of per-client recent aucs; server lacks this info initially -> zeros
            state_vec = np.zeros(len(preferred)+1)
            action_indices, probs = self.rl_policy.get_action(state_vec, sample_k=max(1, num_clients))
            # action_indices are indices (0..num_clients-1) pick intersection
            chosen = []
            for idx in action_indices:
                if idx < len(preferred):
                    chosen.append(preferred[idx])
            if len(chosen) == 0:
                chosen = preferred[:max(1, num_clients)]
        else:
            # default sampling: deterministic first N
            chosen = preferred[:max(1, num_clients)]
        print(f"[SERVER] Round {server_round}: chosen clients {[c.cid for c in chosen]}")
        return chosen
    def aggregate_fit(self, server_round, results, failures):
        """
        After fit returns, compute hierarchical PSO weights using reported AUCs and do weighted average.
        Also compute global AUC and use it as reward for RL.
        """
        round_start = time.time()
        if not results:
            return None
        client_ids = []
        ndarrays = []
        aucs = []
        examples = []
        for client_proxy, fit_res in results:
            # FIXED: Handle string CIDs properly
            cid_str = str(client_proxy.cid)
            client_ids.append(cid_str)
            examples.append(fit_res.num_examples)
            # metrics extraction:
            auc_val = None
            if isinstance(fit_res.metrics, dict):
                auc_val = fit_res.metrics.get("auc")
                if auc_val is None:
                    # Try accuracy as fallback
                    auc_val = fit_res.metrics.get("accuracy")
            if auc_val is None:
                auc_val = float(fit_res.num_examples) / (sum(examples) + 1e-8)  # fallback proxy
            aucs.append(float(auc_val))
            nd = fl.common.parameters_to_ndarrays(fit_res.parameters)
            ndarrays.append(nd)
        
        print(f"[SERVER] Round {server_round}: Received results from {len(results)} clients")
        print(f"[SERVER] Client IDs: {client_ids}")
        print(f"[SERVER] AUCs/Accuracies: {aucs}")
        
        # Decide aggregation weights: PSO vs FedAvg-style
        if self.use_pso:
            if self.pso_mode == "flat":
                weights = flat_optimize_by_metrics(aucs)
                print(f"[SERVER] Flat PSO weights: {weights}")
            else:
                # default: hierarchical PSO
                weights = hierarchical_optimize_by_metrics(
                    aucs,
                    group_count=min(2, max(1, len(aucs) // 2)),
                )
                print(f"[SERVER] Hierarchical PSO weights: {weights}")
            weights = normalize_weights(np.array(weights))
        else:
            # FedAvg-style weighting based on number of examples
            ex_arr = np.array(examples, dtype=float)
            if ex_arr.sum() <= 0:
                weights = np.ones(len(ex_arr), dtype=float) / len(ex_arr)
            else:
                weights = ex_arr / ex_arr.sum()
            print(f"[SERVER] FedAvg-style weights (by num_examples): {weights}")
      
        # Weighted average of ndarrays
        weighted = None

        for arr, w in zip(ndarrays, weights):
            scaled = [a * w for a in arr]
            if weighted is None:
                weighted = [a.copy() for a in scaled]
            else:
                for i in range(len(weighted)):
                    weighted[i] += scaled[i]
        new_parameters = fl.common.ndarrays_to_parameters(weighted)

        # -------- FedAvgM: apply server-side momentum over global weights (if enabled) --------
        if self.baseline_mode == "fedavgm":
            try:
                arrs = fl.common.parameters_to_ndarrays(new_parameters)
                if self.prev_global_params is None:
                    self.prev_global_params = [a.copy() for a in arrs]
                else:
                    for i in range(len(arrs)):
                        arrs[i] = (
                            self.momentum_beta * self.prev_global_params[i]
                            + (1.0 - self.momentum_beta) * arrs[i]
                        )
                    self.prev_global_params = [a.copy() for a in arrs]
                new_parameters = fl.common.ndarrays_to_parameters(arrs)
                print(
                    f"[SERVER] FedAvgM applied with beta={self.momentum_beta}, "
                    f"baseline_mode={self.baseline_mode}"
                )
            except Exception as e:
                print("[SERVER] FedAvgM momentum update failed:", e)

        # Convert final parameters to ndarrays (for logging + checkpoint)
        try:
            arrs = fl.common.parameters_to_ndarrays(new_parameters)
        except Exception as e:
            arrs = []
            print("[SERVER] Failed to convert parameters to ndarrays for logging:", e)

        global_auc = float(np.dot(weights, np.array(aucs)))
        mean_client_auc = float(np.mean(aucs)) if len(aucs) > 0 else 0.0
        print(f"[SERVER] Global weighted AUC/Accuracy: {global_auc:.4f}")

        # -------- Metrics logging (CSV) --------
        round_time = time.time() - round_start
        total_param_bytes = (
            float(sum(a.nbytes for a in arrs)) if len(arrs) > 0 else 0.0
        )
        num_clients = len(results)
        has_rl = self.rl_policy is not None

        # Append a row: round, baseline_mode, num_clients, global_auc, mean_client_auc, use_pso, has_rl, round_time_sec, total_param_bytes
        try:
            write_header = not os.path.exists(METRICS_CSV)
            with open(METRICS_CSV, "a", newline="") as f:
                writer = csv.writer(f)
                if write_header:
                    writer.writerow(
                        [
                            "round",
                            "baseline_mode",
                            "pso_mode",
                            "num_clients",
                            "global_auc",
                            "mean_client_auc",
                            "use_pso",
                            "has_rl",
                            "round_time_sec",
                            "total_param_bytes",
                        ]
                    )
                writer.writerow(
                    [
                        server_round,
                        self.baseline_mode,
                        self.pso_mode,
                        num_clients,
                        global_auc,
                        mean_client_auc,
                        int(self.use_pso),
                        int(has_rl),
                        round_time,
                        total_param_bytes,
                    ]
                )
            print(
                f"[SERVER] Logged metrics for round {server_round} to {METRICS_CSV}"
            )
        except Exception as e_log:
            print("[SERVER] Failed to log metrics CSV:", e_log)

        # -------- RL reward computation --------
        reward = global_auc - self.prev_global_auc
        self.prev_global_auc = global_auc
        state = np.array(aucs + [server_round])
        action = int(np.argmax(weights))
        self.episode_states.append(state)
        self.episode_actions.append(action)
        self.episode_rewards.append(reward)

        if self.rl_policy is not None and len(self.episode_rewards) >= 5:
            try:
                self.rl_policy.train_on_episode(
                    self.episode_states, self.episode_actions, self.episode_rewards
                )
                print("[SERVER] RL policy updated after episode")
            except Exception as e:
                print("[SERVER] RL training failed:", e)
            self.episode_states = []
            self.episode_actions = []
            self.episode_rewards = []

        # -------- Save checkpoint of aggregated parameters for this round --------
        try:
            if len(arrs) == 0:
                arrs = fl.common.parameters_to_ndarrays(new_parameters)
            save_path = os.path.join(CHECKPOINT_DIR, f"round_{server_round}.npz")
            np.savez(save_path, *arrs)
            print(f"[SERVER] Checkpoint saved: {save_path}")
        except Exception as e:
            print("[SERVER] Checkpoint save failed:", e)

        return new_parameters, {"global_auc": global_auc}

class FedGNNServer:
    def __init__(
        self,
        total_clients=6,
        rounds=12,
        use_rl=False,
        use_pso=True,
        baseline="ours",
        pso_mode="hier",
    ):
        self.total_clients = total_clients
        self.rounds = rounds
        self.dynamic_manager = DynamicClientManager(total_clients)
        self.baseline = baseline

        # For baselines, we don't use RL/PSO except ours
        if baseline != "ours":
            self.use_rl = False
            self.use_pso = False
        else:
            self.use_rl = use_rl
            self.use_pso = use_pso

        self.pso_mode = pso_mode
        self.rl_policy = (
            PolicyNet(num_clients=total_clients) if self.use_rl else None
        )

        self.strategy = FedGNNStrategy(
            dynamic_manager=self.dynamic_manager,
            rl_policy=self.rl_policy,
            use_pso=self.use_pso,
            fraction_fit=0.6,
            baseline_mode=self.baseline,
            pso_mode=self.pso_mode,
            local_epochs=1,       # you can later expose via CLI if needed
            fedprox_mu=0.01,
            moon_lambda=1.0,
        )

    def start(self, host="127.0.0.1", port=8080):
        print(
            f"[SERVER] Start Flower server at {host}:{port} for {self.rounds} rounds. "
            f"Baseline={self.baseline}, RL={self.use_rl}, PSO={self.use_pso}, PSO_mode={self.pso_mode}"
        )
        self.dynamic_manager.start_background()
        server_config = ServerConfig(num_rounds=self.rounds)
        fl.server.start_server(
            server_address=f"{host}:{port}",
            config=server_config,
            strategy=self.strategy
        )