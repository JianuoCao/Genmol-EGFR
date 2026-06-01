import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


RESULT_RE = re.compile(
    r"(?P<target>.+)_id(?P<start_id>\d+)_thr(?P<threshold>[^_]+)_(?P<seed>\d+)"
    r"(?P<suffix>_attribution_population_t0p5)?\.csv$")


def read_result(path):
    df = pd.read_csv(path, names=["smiles", "ds", "qed", "sa", "similarity", "extra"])
    df = df.dropna(subset=["smiles"])
    return {
        "rows": len(df),
        "uniqueness": df["smiles"].nunique() / len(df) if len(df) else 0,
        "top_ds": float(df["ds"].max()) if len(df) else float("nan"),
        "mean_ds": float(df["ds"].mean()) if len(df) else float("nan"),
        "top_qed": float(df.loc[df["ds"].idxmax(), "qed"]) if len(df) else float("nan"),
        "top_sa": float(df.loc[df["ds"].idxmax(), "sa"]) if len(df) else float("nan"),
        "top_similarity": float(df.loc[df["ds"].idxmax(), "similarity"]) if len(df) else float("nan"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="scripts/exps/lead/results")
    parser.add_argument("--threshold", default="0.4")
    parser.add_argument("--out", default="scripts/exps/lead/results/full_compare_summary.csv")
    args = parser.parse_args()

    rows = []
    for path in sorted(Path(args.results_dir).glob("*.csv")):
        match = RESULT_RE.match(path.name)
        if not match:
            continue
        if match.group("threshold") != args.threshold:
            continue
        method = "attribution" if match.group("suffix") else "random"
        metrics = read_result(path)
        rows.append({
            "target": match.group("target"),
            "start_id": int(match.group("start_id")),
            "threshold": match.group("threshold"),
            "seed": int(match.group("seed")),
            "method": method,
            "file": str(path),
            **metrics,
        })

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"[write] {args.out}")
    if df.empty:
        print("[warn] no result files found")
        return

    pivot = df.pivot_table(
        index=["target", "start_id", "threshold", "seed"],
        columns="method",
        values=["top_ds", "uniqueness"],
        aggfunc="first")
    paired = []
    for index, row in pivot.iterrows():
        try:
            random_top = row[("top_ds", "random")]
            attr_top = row[("top_ds", "attribution")]
            random_unique = row[("uniqueness", "random")]
            attr_unique = row[("uniqueness", "attribution")]
        except KeyError:
            continue
        if np.isnan(random_top) or np.isnan(attr_top):
            continue
        paired.append({
            "delta_top_ds": attr_top - random_top,
            "delta_uniqueness": attr_unique - random_unique,
            "attr_wins_top_ds": attr_top > random_top,
        })

    paired_df = pd.DataFrame(paired)
    print("[overall]")
    print(df.groupby("method")[["top_ds", "uniqueness", "mean_ds"]].mean().round(4))
    if not paired_df.empty:
        print("[paired]")
        print(paired_df.agg({
            "delta_top_ds": "mean",
            "delta_uniqueness": "mean",
            "attr_wins_top_ds": "mean",
        }).round(4))


if __name__ == "__main__":
    main()
