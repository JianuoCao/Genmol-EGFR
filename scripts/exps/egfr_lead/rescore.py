import argparse
import csv
import os
import sys
from dataclasses import asdict

import pandas as pd
from rdkit import Chem

sys.path.append(os.path.realpath("."))
sys.path.append(os.path.realpath("src"))

from scripts.exps.egfr_lead.oracle import (  # noqa: E402
    CsvDockingScorer,
    EgfrOracle,
    ExternalAdmetAiBbbScorer,
)


def canonicalize(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--docking_cache", required=True)
    parser.add_argument("--bbb_cache", required=True)
    parser.add_argument("--top_n", type=int, default=100)
    parser.add_argument("--sort_by", default="score")
    parser.add_argument("--admet_python", default="/home/zhangxs/anaconda3/envs/admet-ai/bin/python")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    if "smiles" not in df.columns:
        raise ValueError(f"{args.input_csv} must contain a smiles column")
    if args.sort_by not in df.columns:
        raise ValueError(f"{args.input_csv} has no {args.sort_by!r} column")

    df = df.copy()
    df["smiles"] = df["smiles"].map(canonicalize)
    df = df.dropna(subset=["smiles"]).drop_duplicates("smiles")
    df = df.sort_values(args.sort_by, ascending=False)
    if args.top_n and args.top_n > 0:
        df = df.head(args.top_n)

    docking_scorer = CsvDockingScorer(args.docking_cache)
    bbb_scorer = ExternalAdmetAiBbbScorer(args.bbb_cache, admet_python=args.admet_python)
    oracle = EgfrOracle(
        docking_scorer=docking_scorer,
        use_docking=True,
        bbb_scorer=bbb_scorer,
        fallback_bbb_to_proxy=False,
    )

    rows = []
    missing_docking = 0
    for _, original in df.iterrows():
        components = oracle.score_components(original["smiles"])
        row = asdict(components)
        row["d_bbb_source"] = "admet_ai"
        for col in ("seed_name", "seed_similarity"):
            if col in original:
                row[col] = original[col]
        for col in ("score", "d_bbb", "d_mut", "d_wt", "delta_d"):
            if col in original:
                row[f"stage1_{col}"] = original[col]
        if row["d_mut"] is None or row["d_wt"] is None:
            missing_docking += 1
        rows.append(row)

    if not rows:
        raise ValueError("No valid molecules to rescore")

    folder = os.path.dirname(args.output_csv)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(args.output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"rescored={len(rows)} output={args.output_csv}")
    if missing_docking:
        print(f"warning: missing docking scores for {missing_docking} molecules")


if __name__ == "__main__":
    main()
