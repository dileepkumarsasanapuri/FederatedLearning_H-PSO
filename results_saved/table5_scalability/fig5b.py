import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# We are inside results_saved/table5_scalability
BASE = Path(".")

edge_dir = BASE / "edge"
ton_dir = BASE / "ton"

client_counts = [10, 15, 20, 25]

def load_avg_time(dir_path, prefix):
    times = []
    for c in client_counts:
        file = dir_path / f"ours_c{c}_{prefix}.csv"
        df = pd.read_csv(file)
        # round_time_sec exists per round
        times.append(df["round_time_sec"].mean())
    return times

edge_time = load_avg_time(edge_dir, "edge")
ton_time  = load_avg_time(ton_dir, "ton")

plt.figure(figsize=(6, 4))

plt.plot(client_counts, edge_time, marker="o", linewidth=2, label="Edge-IIoT")
plt.plot(client_counts, ton_time, marker="s", linewidth=2, label="TON-IoT")

plt.xlabel("Number of Clients")
plt.ylabel("Avg Round Time (s)")
plt.title("Scalability – Average Round Time vs Number of Clients")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig("fig5b_round_time.png", dpi=300)
plt.show()
