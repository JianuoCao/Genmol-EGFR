import argparse
import csv
from pathlib import Path

import pandas as pd
from rdkit import Chem


def canonicalize(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def extract_bbb_probability(row):
    for key in ("BBB_Martins", "Blood-Brain Barrier Penetration"):
        if key in row:
            return row[key]
    for key, value in row.items():
        key_lower = str(key).lower()
        if "bbb" in key_lower and "percentile" not in key_lower:
            return value
        if "blood-brain barrier penetration" in key_lower and "percentile" not in key_lower:
            return value
    raise KeyError("Could not find BBB_Martins or BBB probability in ADMET-AI output")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--smiles_col", default="smiles")
    parser.add_argument("--batch_size", type=int, default=256)
    args = parser.parse_args()

    from admet_ai import ADMETModel

    df = pd.read_csv(args.input_csv)
    if args.smiles_col not in df.columns:
        raise ValueError(f"{args.input_csv} must contain a {args.smiles_col!r} column")

    smiles = []
    seen = set()
    for raw_smiles in df[args.smiles_col].dropna().astype(str):
        can = canonicalize(raw_smiles)
        if can is None or can in seen:
            continue
        seen.add(can)
        smiles.append(can)

    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    model = ADMETModel(include_physchem=False, drugbank_path=None, num_workers=0)

    with open(args.output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["smiles", "d_bbb"])
        writer.writeheader()

        for start in range(0, len(smiles), args.batch_size):
            batch = smiles[start : start + args.batch_size]
            preds = model.predict(smiles=batch)
            records = preds.to_dict(orient="records") if hasattr(preds, "to_dict") else preds
            for smi, row in zip(batch, records):
                writer.writerow({"smiles": smi, "d_bbb": float(extract_bbb_probability(row))})
            print(f"wrote {min(start + args.batch_size, len(smiles))}/{len(smiles)}")


if __name__ == "__main__":
    main()
