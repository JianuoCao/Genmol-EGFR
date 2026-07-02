import os
import sys

sys.path.append(os.path.realpath("."))

from scripts.exps.egfr_lead.oracle import EgfrOracle, TableDockingScorer


CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
BENZENE = "c1ccccc1"


def main() -> None:
    docking = TableDockingScorer(
        {
            CAFFEINE: (-10.5, -7.5),  # strong mutant, weak WT: ideal selectivity
            ASPIRIN: (-10.5, -10.0),  # strong mutant, also strong WT: poor selectivity
            BENZENE: (-6.5, -4.0),  # weak mutant: poor affinity
        }
    )
    oracle = EgfrOracle(docking_scorer=docking, use_docking=True)

    for name, smiles in {
        "ideal": CAFFEINE,
        "nonselective": ASPIRIN,
        "weak_mut": BENZENE,
        "missing": "CCO",
    }.items():
        c = oracle.score_components(smiles)
        print(
            f"{name:12s} score={c.score:.3f} "
            f"D_mut={c.d_mut} D_wt={c.d_wt} delta={c.delta_d} "
            f"d_aff={c.d_aff:.3f} d_sel={c.d_sel:.3f}"
        )


if __name__ == "__main__":
    main()
