import argparse

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument("-d", "--sim_thr", type=float, default=0.25)
    parser.add_argument("--min_qed", type=float, default=0.25)
    parser.add_argument("--min_d_sa", type=float, default=0.25)
    args = parser.parse_args()

    df = pd.read_csv(args.file)
    if df.empty:
        print("EGFR lead optimization produced no rows")
        return

    total = len(df)
    df = df.drop_duplicates(subset=["smiles"])
    print(f"Rows:\t\t{total}")
    print(f"Uniqueness:\t{len(df) / total:.4f}")

    filtered = df[
        (df["seed_similarity"] >= args.sim_thr)
        & (df["d_qed"] >= args.min_qed)
        & (df["d_sa"] >= args.min_d_sa)
    ]
    if filtered.empty:
        print("EGFR lead optimization failed under the requested filters")
        return

    top = filtered.sort_values(by="score", ascending=False).iloc[0]
    print(f"Top score:\t{top['score']:.4f}")
    print(f"Top mol:\t{top['smiles']}")
    print(
        "Components:\t"
        f"aff={top['d_aff']:.3f} sel={top['d_sel']:.3f} bbb={top['d_bbb']:.3f} "
        f"qed={top['d_qed']:.3f} sa={top['d_sa']:.3f} sim={top['seed_similarity']:.3f}"
    )
    if "d_mut" in top and pd.notna(top["d_mut"]):
        print(f"Docking:\td_mut={top['d_mut']:.3f} d_wt={top['d_wt']:.3f} delta={top['delta_d']:.3f}")


if __name__ == "__main__":
    main()
