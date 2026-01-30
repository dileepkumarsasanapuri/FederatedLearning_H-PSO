import pandas as pd
from pathlib import Path

BASE = Path(".")  # we are already inside results_saved/table1

files = {
    "Edge-IIoT": {
        "FedAvg":   BASE / "edge" / "edge_fedavg_clean.csv",
        "FedAvgM":  BASE / "edge" / "edge_fedavgm_clean.csv",
        "FedProx":  BASE / "edge" / "edge_fedprox_clean.csv",
        "MOON":     BASE / "edge" / "edge_moon_clean.csv",
        "OURS":     BASE / "edge" / "edge_ours_clean.csv",
    },
    "TON-IoT": {
        "FedAvg":   BASE / "ton" / "ton_fedavg_clean.csv",
        "FedAvgM":  BASE / "ton" / "ton_fedavgm_clean.csv",
        "FedProx":  BASE / "ton" / "ton_fedprox_clean.csv",
        "MOON":     BASE / "ton" / "ton_moon_clean.csv",
        "OURS":     BASE / "ton" / "ton_ours_clean.csv",
    },
}

rows = []

for dataset, methods in files.items():
    for method, path in methods.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing CSV: {path}")

        df = pd.read_csv(path)

        best_auc = df["global_auc"].max()
        final_auc = df["global_auc"].iloc[-1]
        avg_client_auc = df["mean_client_auc"].mean()

        # First round where we hit 95% of best AUC
        threshold = 0.95 * best_auc
        hit = df[df["global_auc"] >= threshold]
        conv_round = int(hit["round"].iloc[0]) if not hit.empty else int(df["round"].iloc[-1])

        rows.append([
            dataset,
            method,
            round(best_auc * 100, 2),
            round(final_auc * 100, 2),
            round(avg_client_auc * 100, 2),
            conv_round,
        ])

table1 = pd.DataFrame(
    rows,
    columns=[
        "Dataset",
        "Method",
        "Best Global AUC (%)",
        "Final Global AUC (%)",
        "Avg Client AUC (%)",
        "Convergence Round",
    ],
)

print("\n=== TABLE 1 — Main Results (Clean) ===")
print(table1.to_string(index=False))

# Save summary CSV
out = BASE / "table1_summary.csv"
table1.to_csv(out, index=False)
print(f"\n✅ Saved summary to: {out.resolve()}")
