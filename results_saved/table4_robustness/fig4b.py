import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(".")

attacks_dir = BASE / "attacks"

files = {
    ("Edge-IIoT", "Label Flipping"): attacks_dir / "lableflip_edge.csv",
    ("TON-IoT", "Backdoor"):          attacks_dir / "backdoor_ton.csv",
}

rows = []
for (dataset, attack), path in files.items():
    df = pd.read_csv(path)
    final_auc = df["global_auc"].iloc[-1] * 100.0
    rows.append((dataset, attack, final_auc))

df_plot = pd.DataFrame(rows, columns=["Dataset", "Attack", "FinalAUC"])

# Simple bar chart
ax = df_plot.plot(
    x="Attack",
    y="FinalAUC",
    kind="bar",
    rot=0,
    figsize=(5, 4),
)

ax.set_ylabel("Final Global AUC (%)")
ax.set_xlabel("Attack Type")
ax.set_title("Robustness Against Poisoning Attacks")
ax.grid(axis="y")

plt.tight_layout()
plt.savefig("fig4b_attack_types.png", dpi=300)
plt.show()
