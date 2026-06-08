import os
import sys

sys.path.append(os.path.realpath("."))

from scripts.exps.egfr_lead.docking import parse_vina_affinities


def main() -> None:
    output = """
-----+------------+----------+----------
   1        -10.5      0.000      0.000
   2         -9.7      1.234      2.345
Writing output ... done.
"""
    scores = parse_vina_affinities(output)
    assert scores == [-10.5, -9.7], scores
    print("parse_vina_affinities ok")


if __name__ == "__main__":
    main()
