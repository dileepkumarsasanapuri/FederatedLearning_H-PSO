import pandas as pd
from pathlib import Path

# We are inside results_saved/table3_pso
BASE = Path(".")

files = {
    "Edge-IIoT": {
        "Flat PSO":       BASE /  "edge" / "flat_pso_edge.csv",
        "Hierarchical PSO": BASE /  "edge" / "hier_pso_edge.csv",
    },
    "TON-IoT": {
        "Flat PSO":       BASE /  "ton" / "flat_pso_ton.csv",
        "Hierarchical PSO": BASE /  "ton" / "hier_pso_ton.csv",
    },
}

rows = []

for dataset, variants in files.items():
    for variant_name, path in variants.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing CSV: {path}")

        df = pd.read_csv(path)

        # expected columns: round, global_auc, mean_client_auc, round_time_sec
        best_auc = df["global_auc"].max()
        final_auc = df["global_auc"].iloc[-1]
        avg_client_auc = df["mean_client_auc"].mean()
        avg_round_time = df["round_time_sec"].mean()

        # convergence round = first round with >= 95% of best AUC
        threshold = 0.95 * best_auc
        hit = df[df["global_auc"] >= threshold]
        if not hit.empty:
            conv_round = int(hit["round"].iloc[0])
        else:
            conv_round = int(df["round"].iloc[-1])

        rows.append([
            dataset,
            variant_name,
            round(best_auc, 3),         # keep AUC in 0–1 form like Table 2
            round(final_auc, 3),
            round(avg_client_auc, 3),
            conv_round,
            round(avg_round_time, 3),
        ])

table3 = pd.DataFrame(
    rows,
    columns=[
        "Dataset",
        "PSO Variant",
        "Best Global AUC",
        "Final Global AUC",
        "Avg Client AUC",
        "Convergence Round",
        "Avg Round Time (s)",
    ],
)

print("\n=== TABLE 3 — Flat PSO vs Hierarchical PSO ===")
print(table3.to_string(index=False))

# Save pretty version for LaTeX/Word
out_path = BASE / "table3_pso_summary.csv"
table3.to_csv(out_path, index=False)
print(f"\n✅ Saved summary to: {out_path.resolve()}")
