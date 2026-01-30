import pandas as pd
from pathlib import Path

BASE = Path(".")

files = {
    "Edge-IIoT": {
        10: BASE / "edge"/"ours_c10_edge.csv",
        15: BASE / "edge"/"ours_c15_edge.csv",
        20: BASE / "edge"/"ours_c20_edge.csv",
        25: BASE / "edge"/"ours_c25_edge.csv",
    },
    "TON-IoT": {
        10: BASE / "ton"/"ours_c10_ton.csv",
        15: BASE / "ton"/"ours_c15_ton.csv",
        20: BASE / "ton"/"ours_c20_ton.csv",
        25: BASE / "ton"/"ours_c25_ton.csv",
    },
}

rows = []

for dataset, client_map in files.items():
    for clients, path in client_map.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing CSV: {path}")

        df = pd.read_csv(path)

        best_auc = df["global_auc"].max() * 100.0
        final_auc = df["global_auc"].iloc[-1] * 100.0
        avg_round_time = df["round_time_sec"].mean()

        rows.append([
            dataset,
            clients,
            round(best_auc, 2),
            round(final_auc, 2),
            round(avg_round_time, 3),
        ])

table5 = pd.DataFrame(
    rows,
    columns=[
        "Dataset",
        "Number of Clients",
        "Best Global AUC (%)",
        "Final Global AUC (%)",
        "Avg Round Time (s)",
    ],
)

print("\n=== TABLE 5 — Scalability Analysis (OURS) ===")
print(table5.to_string(index=False))

out_path = BASE / "table5_scalability_summary.csv"
table5.to_csv(out_path, index=False)
print(f"\n✅ Saved summary to: {out_path.resolve()}")
