import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# We are inside results_saved/table5_scalability
BASE = Path(".")

edge_dir = BASE / "edge"
ton_dir = BASE / "ton"

# Order matters
client_counts = [10, 15, 20, 25]

def load_final_auc(dir_path, prefix):
    finals = []
    for c in client_counts:
        file = dir_path / f"ours_c{c}_{prefix}.csv"
        df = pd.read_csv(file)
        finals.append(df["global_auc"].iloc[-1] * 100.0)
    return finals

edge_final = load_final_auc(edge_dir, "edge")
ton_final  = load_final_auc(ton_dir, "ton")

# ---- Plot ----
plt.figure(figsize=(6, 4))

plt.plot(client_counts, edge_final, marker="o", linewidth=2, label="Edge-IIoT")
plt.plot(client_counts, ton_final, marker="s", linewidth=2, label="TON-IoT")

plt.xlabel("Number of Clients")
plt.ylabel("Final Global AUC (%)")
plt.title("Scalability of FedGNN (OURS) vs Number of Clients")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig("fig5_scalability.png", dpi=300)
plt.show()
