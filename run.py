# run.py
import multiprocessing as mp
import time
import os
import shutil
import argparse
import random

from fedgnn.server import FedGNNServer
from fedgnn.client import start_client_process

RESULTS = os.path.join(os.path.dirname(__file__), "results")


def cleanup_results():
    if os.path.exists(RESULTS):
        shutil.rmtree(RESULTS)
    os.makedirs(RESULTS, exist_ok=True)


def run_server(total_clients, rounds, use_rl, use_pso, baseline, pso_mode):
    srv = FedGNNServer(
        total_clients=total_clients,
        rounds=rounds,
        use_rl=use_rl,
        use_pso=use_pso,
        baseline=baseline,
        pso_mode=pso_mode,
    )
    srv.start(host="127.0.0.1", port=8080)


def run_client(cid, server_address, total_clients, dataset, is_malicious, attack_type):
    start_client_process(
        cid,
        server_address=server_address,
        total_clients=total_clients,
        dataset=dataset,
        is_malicious=is_malicious,
        attack_type=attack_type,
    )


def simulate(
    total_clients=4,
    rounds=12,
    use_rl=True,
    dataset="edgeiiot",
    use_pso=True,
    baseline="ours",
    poison_rate=0.0,
    pso_mode="hier",
    attack_type="label_flip",
):
    print(
        f"[RUN] simulate(total_clients={total_clients}, rounds={rounds}, "
        f"use_rl={use_rl}, use_pso={use_pso}, baseline={baseline}, "
        f"dataset={dataset}, poison_rate={poison_rate}, pso_mode={pso_mode}, "
        f"attack_type={attack_type})"
    )

    cleanup_results()

    # Decide malicious clients based on poison_rate
    n_malicious = int(round(poison_rate * total_clients))
    all_ids = list(range(total_clients))
    malicious_ids = set(random.sample(all_ids, n_malicious)) if n_malicious > 0 else set()
    print(f"[RUN] Malicious client IDs: {sorted(malicious_ids)}")

    # Start server
    p_server = mp.Process(
        target=run_server,
        args=(total_clients, rounds, use_rl, use_pso, baseline, pso_mode),
        daemon=True,
    )
    p_server.start()

    # Give server time to start
    time.sleep(10.0)

    # Start clients
    procs = []
    for cid in range(total_clients):
        is_malicious = cid in malicious_ids
        p = mp.Process(
            target=run_client,
            args=(cid, "127.0.0.1:8080", total_clients, dataset, is_malicious, attack_type),
        )
        p.start()
        procs.append(p)
        time.sleep(1.0)

    # Wait for all clients
    try:
        for p in procs:
            p.join()
    except KeyboardInterrupt:
        print("Interrupted; terminating child processes...")
        for p in procs:
            p.terminate()
        p_server.terminate()


def parse_args():
    parser = argparse.ArgumentParser(description="FedGNN-RL Federated Simulation Runner")

    parser.add_argument(
        "--clients",
        type=int,
        default=10,
        help="Total number of federated clients to simulate (default: 10)",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=50,
        help="Number of FL rounds to run (default: 50)",
    )
    parser.add_argument(
        "--use-rl",
        action="store_true",
        help="Enable RL-based client selection (off by default)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="edgeiiot",
        choices=["edgeiiot", "ton_iot"],
        help="Which dataset to use: 'edgeiiot' or 'ton_iot' (default: edgeiiot)",
    )
    parser.add_argument(
        "--no-pso",
        action="store_true",
        help="Disable PSO-based aggregation (default: PSO is enabled)",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default="ours",
        choices=["ours", "fedavg", "fedavgm", "fedprox", "moon"],
        help=(
            "FL strategy: 'ours' (RL/PSO GNN), 'fedavg', 'fedavgm' (momentum), "
            "'fedprox' (proximal FL), or 'moon' (contrastive FL)"
        ),
    )
    parser.add_argument(
        "--poison-rate",
        type=float,
        default=0.0,
        help="Fraction of clients that are malicious (0.0–1.0, default: 0.0 = no poisoning)",
    )
    parser.add_argument(
        "--pso-mode",
        type=str,
        default="hier",
        choices=["hier", "flat"],
        help="PSO variant when PSO is enabled: 'hier' (hierarchical, default) or 'flat'.",
    )
    parser.add_argument(
        "--attack-type",
        type=str,
        default="label_flip",
        choices=["label_flip", "backdoor", "none"],
        help="Poisoning mode for malicious clients: 'label_flip', 'backdoor', or 'none'.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    use_pso = not args.no_pso

    simulate(
        total_clients=args.clients,
        rounds=args.rounds,
        use_rl=args.use_rl,
        dataset=args.dataset,
        use_pso=use_pso,
        baseline=args.baseline,
        poison_rate=args.poison_rate,
        pso_mode=args.pso_mode,
        attack_type=args.attack_type,
    )
