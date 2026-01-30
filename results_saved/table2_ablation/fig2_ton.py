# fig2_ablation_convergence.py
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(".")

files = {
    "FedAvg (GAT)": BASE / "ton"/"fedavg_ton.csv",
    "RL only":      BASE / "ton"/"rl_only_ton.csv",
    "PSO only":     BASE /"ton"/ "pso_only_ton.csv",
    "Full (RL + PSO)": BASE /"ton"/ "full_ton.csv",
}

plt.figure(figsize=(5, 4))

for name, path in files.items():
    df = pd.read_csv(path)
    plt.plot(df["round"], df["global_auc"] * 100.0, label=name)

plt.title("Ablation – ton-IIoT")
plt.xlabel("Round")
plt.ylabel("Global AUC (%)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("fig2_ablation_ton.png", dpi=300)
plt.show()
