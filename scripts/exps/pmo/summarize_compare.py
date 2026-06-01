import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.exps.pmo.main.optimizer import top_auc


RESULT_RE = re.compile(
    r"(?P<oracle>.+)_(?P<seed>\d+)"
    r"(?P<suffix>_attribution_(?P<scorer>[^_]+)_t(?P<temp>[^.]+))?\.csv$"
)


def read_result(path, max_oracle_calls, freq_log):
    df = pd.read_csv(path, names=["smiles", "score"])
    df = df.dropna(subset=["smiles"]).drop_duplicates(subset=["smiles"])
    df = df.iloc[:max_oracle_calls]
    if df.empty:
        return {
            "rows": 0,
            "avg_top1": np.nan,
            "avg_top10": np.nan,
            "avg_top100": np.nan,
            "auc_top1": np.nan,
            "auc_top10": np.nan,
            "auc_top100": np.nan,
        }

    sorted_df = df.sort_values(by="score", ascending=False)
    mol_dict = {
        df.iloc[i]["smiles"]: [df.iloc[i]["score"], df.index[i]]
        for i in range(len(df))
    }
    return {
        "rows": len(df),
        "avg_top1": float(sorted_df.iloc[0]["score"]),
        "avg_top10": float(sorted_df.iloc[:10]["score"].mean()),
        "avg_top100": float(sorted_df.iloc[:100]["score"].mean()),
        "auc_top1": float(top_auc(mol_dict, 1, True, freq_log, max_oracle_calls)),
        "auc_top10": float(top_auc(mol_dict, 10, True, freq_log, max_oracle_calls)),
        "auc_top100": float(top_auc(mol_dict, 100, True, freq_log, max_oracle_calls)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="scripts/exps/pmo/main/genmol/results")
    parser.add_argument("--out", default="scripts/exps/pmo/main/genmol/results/full_compare_summary.csv")
    parser.add_argument("--max_oracle_calls", type=int, default=10000)
    parser.add_argument("--freq_log", type=int, default=100)
    args = parser.parse_args()

    rows = []
    for path in sorted(Path(args.results_dir).glob("*.csv")):
        match = RESULT_RE.match(path.name)
        if not match:
            continue
        method = "attribution" if match.group("suffix") else "random"
        rows.append({
            "oracle": match.group("oracle"),
            "seed": int(match.group("seed")),
            "method": method,
            "scorer": match.group("scorer") or "",
            "temp": (match.group("temp") or "").replace("p", "."),
            "file": str(path),
            **read_result(path, args.max_oracle_calls, args.freq_log),
        })

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"[write] {args.out}")
    if df.empty:
        print("[warn] no result files found")
        return

    print("[overall]")
    print(df.groupby("method")[["avg_top1", "avg_top10", "avg_top100", "auc_top10"]].mean().round(4))

    pivot = df.pivot_table(
        index=["oracle", "seed"],
        columns="method",
        values=["avg_top1", "avg_top10", "avg_top100", "auc_top10"],
        aggfunc="first",
    )
    paired = []
    for index, row in pivot.iterrows():
        try:
            paired.append({
                "delta_avg_top1": row[("avg_top1", "attribution")] - row[("avg_top1", "random")],
                "delta_avg_top10": row[("avg_top10", "attribution")] - row[("avg_top10", "random")],
                "delta_avg_top100": row[("avg_top100", "attribution")] - row[("avg_top100", "random")],
                "delta_auc_top10": row[("auc_top10", "attribution")] - row[("auc_top10", "random")],
                "attr_wins_avg_top10": row[("avg_top10", "attribution")] > row[("avg_top10", "random")],
            })
        except KeyError:
            continue

    paired_df = pd.DataFrame(paired)
    if not paired_df.empty:
        print("[paired]")
        print(paired_df.mean(numeric_only=True).round(4))


if __name__ == "__main__":
    main()
