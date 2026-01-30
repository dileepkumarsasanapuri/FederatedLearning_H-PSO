# fig1_convergence.py
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(".")

methods_edge = {
    "FedAvg":  BASE / "edge" / "edge_fedavg_clean.csv",
    "FedAvgM": BASE / "edge" / "edge_fedavgm_clean.csv",
    "FedProx": BASE / "edge" / "edge_fedprox_clean.csv",
    "MOON":    BASE / "edge" / "edge_moon_clean.csv",
    "OURS":    BASE / "edge" / "edge_ours_clean.csv",
}

methods_ton = {
    "FedAvg":  BASE / "ton" / "ton_fedavg_clean.csv",
    "FedAvgM": BASE / "ton" / "ton_fedavgm_clean.csv",
    "FedProx": BASE / "ton" / "ton_fedprox_clean.csv",
    "MOON":    BASE / "ton" / "ton_moon_clean.csv",
    "OURS":    BASE / "ton" / "ton_ours_clean.csv",
}

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

# Edge-IIoT
ax = axes[0]
for name, path in methods_edge.items():
    df = pd.read_csv(path)
    ax.plot(df["round"], df["global_auc"] * 100.0, label=name)
ax.set_title("Edge-IIoT")
ax.set_xlabel("Round")
ax.set_ylabel("Global AUC (%)")
ax.grid(True)
ax.legend()

# TON-IoT
ax = axes[1]
for name, path in methods_ton.items():
    df = pd.read_csv(path)
    ax.plot(df["round"], df["global_auc"] * 100.0, label=name)
ax.set_title("TON-IoT")
ax.set_xlabel("Round")
ax.grid(True)

plt.tight_layout()
plt.savefig("fig1_convergence_baselines.png", dpi=300)
plt.show()
