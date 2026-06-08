import csv
import os
import sys
import tempfile

sys.path.append(os.path.realpath("."))

from scripts.exps.egfr_lead.oracle import CsvDockingScorer, EgfrOracle, TableDockingScorer


CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_path = os.path.join(tmpdir, "docking_cache.csv")
        with open(cache_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["smiles", "d_mut", "d_wt"])
            writer.writerow([CAFFEINE, -10.5, -7.5])

        fallback = TableDockingScorer({ASPIRIN: (-10.5, -10.0)})
        docking = CsvDockingScorer(cache_path, fallback_scorer=fallback)
        oracle = EgfrOracle(docking_scorer=docking, use_docking=True)

        for name, smiles in {"cached": CAFFEINE, "fallback": ASPIRIN, "missing": "CCO"}.items():
            c = oracle.score_components(smiles)
            print(
                f"{name:8s} score={c.score:.3f} "
                f"D_mut={c.d_mut} D_wt={c.d_wt} d_aff={c.d_aff:.3f} d_sel={c.d_sel:.3f}"
            )

        with open(cache_path, newline="") as f:
            rows = list(csv.DictReader(f))
        print(f"cache_rows={len(rows)}")


if __name__ == "__main__":
    main()
