import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


RESULT_RE = re.compile(
    r"egfr_seed_id(?P<start_id>\d+)_thr(?P<threshold>[^_]+)_(?P<seed>\d+)"
    r"(?P<suffix>_attribution_population_t0p5)?\.csv$"
)


def read_result(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=["smiles"])
    if df.empty:
        return {
            "rows": 0,
            "uniqueness": 0.0,
            "top_score": float("nan"),
            "mean_score": float("nan"),
            "top_d_aff": float("nan"),
            "top_d_sel": float("nan"),
            "top_d_bbb": float("nan"),
            "top_qed": float("nan"),
            "top_d_sa": float("nan"),
            "top_similarity": float("nan"),
        }
    top = df.loc[df["score"].idxmax()]
    return {
        "rows": len(df),
        "uniqueness": df["smiles"].nunique() / len(df),
        "top_score": float(df["score"].max()),
        "mean_score": float(df["score"].mean()),
        "top_d_aff": float(top["d_aff"]),
        "top_d_sel": float(top["d_sel"]),
        "top_d_bbb": float(top["d_bbb"]),
        "top_qed": float(top["d_qed"]),
        "top_d_sa": float(top["d_sa"]),
        "top_similarity": float(top["seed_similarity"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="scripts/exps/egfr_lead/results")
    parser.add_argument("--threshold", default="0.25")
    parser.add_argument("--out", default="scripts/exps/egfr_lead/results/full_compare_summary.csv")
    args = parser.parse_args()

    rows = []
    for path in sorted(Path(args.results_dir).glob("*.csv")):
        match = RESULT_RE.match(path.name)
        if not match or match.group("threshold") != args.threshold:
            continue
        method = "attribution" if match.group("suffix") else "random"
        rows.append({
            "start_id": int(match.group("start_id")),
            "threshold": match.group("threshold"),
            "seed": int(match.group("seed")),
            "method": method,
            "file": str(path),
            **read_result(path),
        })

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"[write] {args.out}")
    if df.empty:
        print("[warn] no result files found")
        return

    print("[overall]")
    print(df.groupby("method")[["top_score", "uniqueness", "mean_score"]].mean().round(4))

    pivot = df.pivot_table(
        index=["start_id", "threshold", "seed"],
        columns="method",
        values=["top_score", "uniqueness"],
        aggfunc="first",
    )
    paired = []
    for _, row in pivot.iterrows():
        try:
            random_top = row[("top_score", "random")]
            attr_top = row[("top_score", "attribution")]
            random_unique = row[("uniqueness", "random")]
            attr_unique = row[("uniqueness", "attribution")]
        except KeyError:
            continue
        if np.isnan(random_top) or np.isnan(attr_top):
            continue
        paired.append({
            "delta_top_score": attr_top - random_top,
            "delta_uniqueness": attr_unique - random_unique,
            "attr_wins_top_score": attr_top > random_top,
        })

    paired_df = pd.DataFrame(paired)
    if not paired_df.empty:
        print("[paired]")
        print(paired_df.mean(numeric_only=True).round(4))


if __name__ == "__main__":
    main()
