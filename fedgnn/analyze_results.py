import os
import glob
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join("results")

def parse_meta_from_filename(fname: str):
    """
    Expect filenames like:
      metrics_edge_fedavg_clean.csv
      metrics_ton_ours_poison.csv
    Returns dataset, baseline, poison.
    """
    base = os.path.basename(fname)
    name, _ = os.path.splitext(base)
    parts = name.split("_")  # ["metrics", "edge", "fedavg", "clean"]
    if len(parts) < 4:
        return None, None, None
    _, dataset, baseline, poison = parts[:4]
    return dataset, baseline, poison

def load_all_runs():
    pattern = os.path.join(RESULTS_DIR, "metrics_*.csv")
    files = glob.glob(pattern)
    rows = []
    all_dfs = {}
    for path in files:
        dataset, baseline, poison = parse_meta_from_filename(path)
        if dataset is None:
            continue
        df = pd.read_csv(path)
        df["dataset"] = dataset
        df["baseline"] = baseline
        df["poison"] = poison
        all_dfs[(dataset, baseline, poison)] = df

        # Use last round as "final" metrics
        last = df.iloc[-1]
        rows.append(
            {
                "dataset": dataset,
                "baseline": baseline,
                "poison": poison,
                "final_round": int(last["round"]),
                "final_global_auc": float(last["global_auc"]),
                "final_mean_client_auc": float(last["mean_client_auc"]),
                "avg_round_time_sec": float(df["round_time_sec"].mean()),
                "avg_param_bytes": float(df["total_param_bytes"].mean()),
            }
        )

    summary = pd.DataFrame(rows)
    return summary, all_dfs

def save_summary_table(summary: pd.DataFrame):
    out_csv = os.path.join(RESULTS_DIR, "summary_table.csv")
    summary.to_csv(out_csv, index=False)
    print(f"[ANALYZE] Saved summary table to {out_csv}")
    print(summary)

def plot_auc_curves(all_dfs):
    """
    For each (dataset, poison) group, plot global_auc vs round for each baseline.
    """
    for dataset in sorted(set(k[0] for k in all_dfs.keys())):
        for poison in sorted(set(k[2] for k in all_dfs.keys())):
            plt.figure()
            title = f"AUC vs Round - dataset={dataset}, poison={poison}"
            for (ds, baseline, pz), df in all_dfs.items():
                if ds == dataset and pz == poison:
                    plt.plot(
                        df["round"],
                        df["global_auc"],
                        label=baseline,
                    )
            plt.xlabel("Round")
            plt.ylabel("Global AUC")
            plt.title(title)
            plt.legend()
            plt.tight_layout()
            out_png = os.path.join(
                RESULTS_DIR, f"auc_rounds_{dataset}_{poison}.png"
            )
            plt.savefig(out_png)
            plt.close()
            print(f"[ANALYZE] Saved plot: {out_png}")

if __name__ == "__main__":
    summary, all_dfs = load_all_runs()
    save_summary_table(summary)
    plot_auc_curves(all_dfs)
