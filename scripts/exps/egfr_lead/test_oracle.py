import os
import sys

sys.path.append(os.path.realpath("."))

from scripts.exps.egfr_lead.oracle import EAI045_SMILES, OSIMERTINIB_SMILES, EgfrOracle


def main() -> None:
    oracle = EgfrOracle(use_docking=False)
    examples = {
        "osimertinib": OSIMERTINIB_SMILES,
        "EAI045": EAI045_SMILES,
        "invalid": "not_a_smiles",
    }

    for name, smiles in examples.items():
        c = oracle.score_components(smiles)
        print(
            f"{name:12s} score={c.score:.3f} "
            f"bbb={c.d_bbb:.3f} qed={c.d_qed:.3f} sa={c.sa:.2f} d_sa={c.d_sa:.3f} "
            f"mw={c.mw:.1f} logp={c.logp:.2f} tpsa={c.tpsa:.1f}"
        )


if __name__ == "__main__":
    main()
