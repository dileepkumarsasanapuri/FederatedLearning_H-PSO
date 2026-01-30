# fig3_pso_topology.py
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(".")

# These are the same files you used for Table-3
files = {
    ("Edge-IIoT", "Flat PSO"):        BASE /"edge"/ "flat_pso_edge.csv",
    ("Edge-IIoT", "Hierarchical PSO"): BASE / "edge"/"hier_pso_edge.csv",
    ("TON-IoT", "Flat PSO"):          BASE / "ton"/"flat_pso_ton.csv",
    ("TON-IoT", "Hierarchical PSO"):   BASE / "ton"/"hier_pso_ton.csv",
}

rows = []
for (dataset, variant), path in files.items():
    df = pd.read_csv(path)
    final_auc = df["global_auc"].iloc[-1] * 100.0
    rows.append((dataset, variant, final_auc))

df_plot = pd.DataFrame(rows, columns=["Dataset", "Variant", "FinalAUC"])

# Pivot to wide form: rows = Dataset, columns = Variant
pivot = df_plot.pivot(index="Dataset", columns="Variant", values="FinalAUC")

ax = pivot.plot(kind="bar", figsize=(6, 4))
ax.set_ylabel("Final Global AUC (%)")
ax.set_title("Flat PSO vs Hierarchical PSO")
ax.grid(axis="y")

plt.tight_layout()
plt.savefig("fig3_pso_topology.png", dpi=300)
plt.show()
