import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# We are inside results_saved/table4_robustness
BASE = Path(".")

poison_rates = [0.0, 0.1, 0.2, 0.4]
edge_dir = BASE / "edge"
ton_dir = BASE / "ton"

edge_finals = []
ton_finals = []

for p in poison_rates:
    # build file names like ours_p0.0_edge.csv etc.
    edge_path = edge_dir / f"ours_p{p}_edge.csv"
    ton_path  = ton_dir  / f"ours_p{p}_ton.csv"

    edge_df = pd.read_csv(edge_path)
    ton_df  = pd.read_csv(ton_path)

    edge_finals.append(edge_df["global_auc"].iloc[-1] * 100.0)
    ton_finals.append(ton_df["global_auc"].iloc[-1] * 100.0)

x = [int(p * 100) for p in poison_rates]

plt.figure(figsize=(5, 4))
plt.plot(x, edge_finals, marker="o", label="Edge-IIoT")
plt.plot(x, ton_finals, marker="s", label="TON-IoT")

plt.xlabel("Poisoned Clients (%)")
plt.ylabel("Final Global AUC (%)")
plt.title("Robustness vs Poison Rate (OURS)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("fig4a_robustness_poison_rate.png", dpi=300)
plt.show()
