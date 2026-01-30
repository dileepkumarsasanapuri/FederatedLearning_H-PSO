import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(".")

edge_dir = BASE / "edge"
ton_dir = BASE / "ton"

client_counts = [10, 15, 20, 25]

def load_best_auc(dir_path, prefix):
    bests = []
    for c in client_counts:
        file = dir_path / f"ours_c{c}_{prefix}.csv"
        df = pd.read_csv(file)
        bests.append(df["global_auc"].max() * 100.0)  # to %
    return bests

edge_best = load_best_auc(edge_dir, "edge")
ton_best  = load_best_auc(ton_dir, "ton")

plt.figure(figsize=(6, 4))

plt.plot(client_counts, edge_best, marker="o", linewidth=2, label="Edge-IIoT")
plt.plot(client_counts, ton_best, marker="s", linewidth=2, label="TON-IoT")

plt.xlabel("Number of Clients")
plt.ylabel("Best Global AUC (%)")
plt.title("Scalability – Best Global AUC vs Number of Clients")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig("fig5c_best_auc.png", dpi=300)
plt.show()
