import pandas as pd
from pathlib import Path

BASE = Path(".")

# OURS – poison rate sweep
poison_files = {
    "Edge-IIoT": {
        "0%":  BASE / "edge"/ "ours_p0.0_edge.csv",
        "10%": BASE / "edge"/ "ours_p0.1_edge.csv",
        "20%": BASE / "edge"/ "ours_p0.2_edge.csv",
        "40%": BASE / "edge"/ "ours_p0.4_edge.csv",
    },
    "TON-IoT": {
        "0%":  BASE / "ton"/"ours_p0.0_ton.csv",
        "10%": BASE / "ton"/"ours_p0.1_ton.csv",
        "20%": BASE / "ton"/"ours_p0.2_ton.csv",
        "40%": BASE / "ton"/"ours_p0.4_ton.csv",
    },
}

rows = []

for dataset, rates in poison_files.items():
    for rate, path in rates.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing CSV: {path}")

        df = pd.read_csv(path)
        final_auc = df["global_auc"].iloc[-1] * 100
        best_auc = df["global_auc"].max() * 100

        rows.append([
            dataset,
            rate,
            round(best_auc, 2),
            round(final_auc, 2),
        ])

table4_main = pd.DataFrame(
    rows,
    columns=[
        "Dataset",
        "Poisoned Clients (%)",
        "Best Global AUC (%)",
        "Final Global AUC (%)",
    ],
)

print("\n=== TABLE 4(a) — Robustness vs Poison Rate (OURS) ===")
print(table4_main.to_string(index=False))

# Optional: attack-type comparison
attack_rows = []

attack_files = {
    "Edge-IIoT": {
        "Label Flipping": BASE /"attacks"/ "lableflip_edge.csv",
    },
    "TON-IoT": {
        "Backdoor": BASE / "attacks" /"backdoor_ton.csv",
    },
}

for dataset, attacks in attack_files.items():
    for attack_name, path in attacks.items():
        if not path.exists():
            continue

        df = pd.read_csv(path)
        final_auc = df["global_auc"].iloc[-1] * 100

        attack_rows.append([
            dataset,
            attack_name,
            round(final_auc, 2),
        ])

if attack_rows:
    table4_attack = pd.DataFrame(
        attack_rows,
        columns=[
            "Dataset",
            "Attack Type",
            "Final Global AUC (%)",
        ],
    )

    print("\n=== TABLE 4(b) — Attack-Type Robustness ===")
    print(table4_attack.to_string(index=False))

# Save CSVs
table4_main.to_csv("table4_poison_rate_summary.csv", index=False)
if attack_rows:
    table4_attack.to_csv("table4_attack_summary.csv", index=False)

print("\n✅ Table 4 summaries saved.")
