import pandas as pd
from pathlib import Path

# We are inside results_saved/table2_ablation
BASE = Path(".")

files = {
    "Edge-IIoT": {
        "FedAvg (GAT)": BASE / "edge" / "fedavg_edge.csv",
        "RL only":      BASE / "edge" / "rl_only_edge.csv",
        "PSO only":     BASE / "edge" / "pso_only_edge.csv",
        "Full (RL + PSO)": BASE / "edge" / "full_edge.csv",
    },
    "TON-IoT": {
        "FedAvg (GAT)": BASE / "ton" / "fedavg_ton.csv",
        "RL only":      BASE / "ton" / "rl_only_ton.csv",
        "PSO only":     BASE / "ton" / "pso_only_ton.csv",
        "Full (RL + PSO)": BASE / "ton" / "full_ton.csv",
    },
}

rows = []

for dataset, methods in files.items():
    for method_name, path in methods.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing CSV: {path}")

        df = pd.read_csv(path)

        # Required columns in each CSV:
        #   round, global_auc, mean_client_auc, round_time_sec
        best_auc = df["global_auc"].max()
        final_auc = df["global_auc"].iloc[-1]
        avg_client_auc = df["mean_client_auc"].mean()
        avg_round_time = df["round_time_sec"].mean()

        # RL / PSO flags for the pretty columns
        if "Full" in method_name:
            rl_flag = "✅"
            pso_flag = "✅"
        elif "RL only" in method_name:
            rl_flag = "✅"
            pso_flag = "❌"
        elif "PSO only" in method_name:
            rl_flag = "❌"
            pso_flag = "✅"
        else:  # FedAvg (GAT)
            rl_flag = "❌"
            pso_flag = "❌"

        rows.append([
            dataset,
            method_name,
            rl_flag,
            pso_flag,
            round(best_auc, 3),        # keep as 0.xx like in your screenshot
            round(final_auc, 3),
            round(avg_client_auc, 3),
            round(avg_round_time, 2),
        ])

table2 = pd.DataFrame(
    rows,
    columns=[
        "Dataset",
        "Method Variant",
        "RL",
        "PSO",
        "Best Global AUC",
        "Final Global AUC",
        "Avg Client AUC",
        "Avg Round Time (s)",
    ],
)

print("\n=== TABLE 2 — Ablation Study on FedGNN Components ===")
print(table2.to_string(index=False))

# Optional: save to CSV for LaTeX/Word use
out_path = BASE / "table2_ablation_pretty.csv"
table2.to_csv(out_path, index=False)
print(f"\n✅ Saved pretty table to: {out_path.resolve()}")
