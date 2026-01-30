# fig2_ablation_convergence.py
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(".")

files = {
    "FedAvg (GAT)": BASE / "edge"/"fedavg_edge.csv",
    "RL only":      BASE / "edge"/"rl_only_edge.csv",
    "PSO only":     BASE /"edge"/ "pso_only_edge.csv",
    "Full (RL + PSO)": BASE /"edge"/ "full_edge.csv",
}

plt.figure(figsize=(5, 4))

for name, path in files.items():
    df = pd.read_csv(path)
    plt.plot(df["round"], df["global_auc"] * 100.0, label=name)

plt.title("Ablation – Edge-IIoT")
plt.xlabel("Round")
plt.ylabel("Global AUC (%)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("fig2_ablation_edge.png", dpi=300)
plt.show()
