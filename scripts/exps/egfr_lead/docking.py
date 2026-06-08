import argparse
import csv
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from shutil import rmtree, which
from typing import Optional

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


EGFR_DIR = os.path.dirname(os.path.realpath(__file__))
DEFAULT_DOCKING_DIR = os.path.join(EGFR_DIR, "docking")
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(EGFR_DIR)))
sys.path.append(ROOT_DIR)

from scripts.exps.egfr_lead.oracle import EAI045_SMILES, OSIMERTINIB_SMILES  # noqa: E402

DEFAULT_VINA_PROGRAM = os.path.join(ROOT_DIR, "scripts", "exps", "lead", "docking", "qvina02")
DEFAULT_MUT_RECEPTOR = os.path.join(DEFAULT_DOCKING_DIR, "egfr_mut.pdbqt")
DEFAULT_WT_RECEPTOR = os.path.join(DEFAULT_DOCKING_DIR, "egfr_wt.pdbqt")
DEFAULT_OBABEL_PROGRAM = os.path.join(os.path.dirname(sys.executable), "obabel")
if not os.path.exists(DEFAULT_OBABEL_PROGRAM):
    DEFAULT_OBABEL_PROGRAM = "obabel"


@dataclass(frozen=True)
class DockingBox:
    center: tuple[float, float, float]
    size: tuple[float, float, float]


def parse_xyz(raw: str) -> tuple[float, float, float]:
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("expected x,y,z")
    try:
        return tuple(float(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected numeric x,y,z") from exc


def canonicalize(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def parse_vina_affinities(output: str) -> list[float]:
    affinities = []
    in_table = False
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith("-----+"):
            in_table = True
            continue
        if not in_table:
            continue
        if stripped.startswith(("Writing output", "Refine time")):
            break

        match = re.match(r"^(\d+)\s+(-?\d+(?:\.\d+)?)\s+", stripped)
        if match is None:
            if affinities:
                break
            continue
        affinities.append(float(match.group(2)))
    return affinities


class EgfrRealDockingScorer:
    """Dock generated molecules against EGFR mutant and WT receptors.

    Returned scores are raw Vina/GNINA-style affinities in kcal/mol; more
    negative is better. The oracle converts these to desirability values.
    """

    def __init__(
        self,
        mut_receptor: str,
        wt_receptor: str,
        mut_box: DockingBox,
        wt_box: DockingBox,
        vina_program: str = DEFAULT_VINA_PROGRAM,
        obabel_program: str = DEFAULT_OBABEL_PROGRAM,
        exhaustiveness: int = 1,
        num_modes: int = 10,
        cpu: int = 4,
        timeout_gen3d: int = 30,
        timeout_dock: int = 180,
        temp_root: Optional[str] = None,
        keep_tmp: bool = False,
    ):
        self.mut_receptor = mut_receptor
        self.wt_receptor = wt_receptor
        self.mut_box = mut_box
        self.wt_box = wt_box
        self.vina_program = vina_program
        self.obabel_program = obabel_program
        self.exhaustiveness = exhaustiveness
        self.num_modes = num_modes
        self.cpu = cpu
        self.timeout_gen3d = timeout_gen3d
        self.timeout_dock = timeout_dock
        self.keep_tmp = keep_tmp

        self._validate_inputs()
        temp_root = temp_root or os.path.join(DEFAULT_DOCKING_DIR, "tmp")
        os.makedirs(temp_root, exist_ok=True)
        self.temp_dir = tempfile.mkdtemp(prefix="egfr_", dir=temp_root)

    def score_mut(self, smiles: str) -> Optional[float]:
        return self._score(smiles, self.mut_receptor, self.mut_box, "mut")

    def score_wt(self, smiles: str) -> Optional[float]:
        return self._score(smiles, self.wt_receptor, self.wt_box, "wt")

    def _validate_inputs(self) -> None:
        for label, path in (
            ("mutant receptor", self.mut_receptor),
            ("WT receptor", self.wt_receptor),
        ):
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing {label}: {path}")
        for label, path in (
            ("vina program", self.vina_program),
            ("obabel program", self.obabel_program),
        ):
            if not os.path.exists(path) and which(path) is None:
                raise FileNotFoundError(f"Missing {label}: {path}")
        for label, box in (("mutant", self.mut_box), ("WT", self.wt_box)):
            if any(value <= 0 for value in box.size):
                raise ValueError(f"{label} docking box size must be positive")

    def _score(
        self,
        smiles: str,
        receptor_file: str,
        box: DockingBox,
        label: str,
    ) -> Optional[float]:
        key = canonicalize(smiles)
        if key is None:
            return None

        safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
        ligand_mol_file = os.path.join(self.temp_dir, f"ligand_{safe_label}.mol")
        ligand_pdbqt_file = os.path.join(self.temp_dir, f"ligand_{safe_label}.pdbqt")
        docked_pdbqt_file = os.path.join(self.temp_dir, f"docked_{safe_label}.pdbqt")

        try:
            self._gen_3d(key, ligand_mol_file)
            affinities = self._dock(
                receptor_file,
                ligand_mol_file,
                ligand_pdbqt_file,
                docked_pdbqt_file,
                box,
            )
        except Exception as exc:
            print(f"EGFR docking failed for {label}: {key} ({exc})")
            return None

        if not affinities:
            print(f"EGFR docking produced no poses for {label}: {key}")
            return None
        return affinities[0]

    def _gen_3d(self, smiles: str, ligand_mol_file: str) -> None:
        cmd = [self.obabel_program, f"-:{smiles}", "--gen3D", "-O", ligand_mol_file]
        subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            timeout=self.timeout_gen3d,
        )

    def _dock(
        self,
        receptor_file: str,
        ligand_mol_file: str,
        ligand_pdbqt_file: str,
        docked_pdbqt_file: str,
        box: DockingBox,
    ) -> list[float]:
        from openbabel import pybel

        mols = list(pybel.readfile("mol", ligand_mol_file))
        if not mols:
            raise RuntimeError(f"OpenBabel could not read {ligand_mol_file}")
        mols[0].write("pdbqt", ligand_pdbqt_file, overwrite=True)

        cmd = [
            self.vina_program,
            "--receptor",
            receptor_file,
            "--ligand",
            ligand_pdbqt_file,
            "--out",
            docked_pdbqt_file,
            "--center_x",
            str(box.center[0]),
            "--center_y",
            str(box.center[1]),
            "--center_z",
            str(box.center[2]),
            "--size_x",
            str(box.size[0]),
            "--size_y",
            str(box.size[1]),
            "--size_z",
            str(box.size[2]),
            "--cpu",
            str(self.cpu),
            "--num_modes",
            str(self.num_modes),
            "--exhaustiveness",
            str(self.exhaustiveness),
        ]
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            timeout=self.timeout_dock,
        )
        return parse_vina_affinities(result.stdout)

    def __del__(self):
        if getattr(self, "keep_tmp", True):
            return
        temp_dir = getattr(self, "temp_dir", None)
        if temp_dir and os.path.exists(temp_dir):
            rmtree(temp_dir)


def append_docking_row(cache_path: str, smiles: str, d_mut: float, d_wt: float) -> None:
    folder = os.path.dirname(cache_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    needs_header = not os.path.exists(cache_path) or os.path.getsize(cache_path) == 0
    with open(cache_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["smiles", "d_mut", "d_wt"])
        if needs_header:
            writer.writeheader()
        writer.writerow({"smiles": smiles, "d_mut": d_mut, "d_wt": d_wt})


def build_scorer_from_args(args) -> EgfrRealDockingScorer:
    return EgfrRealDockingScorer(
        mut_receptor=args.mut_receptor,
        wt_receptor=args.wt_receptor,
        mut_box=DockingBox(args.mut_box_center, args.mut_box_size),
        wt_box=DockingBox(args.wt_box_center, args.wt_box_size),
        vina_program=args.vina_program,
        obabel_program=args.obabel_program,
        exhaustiveness=args.docking_exhaustiveness,
        num_modes=args.docking_num_modes,
        cpu=args.docking_cpu,
        timeout_gen3d=args.timeout_gen3d,
        timeout_dock=args.timeout_dock,
        keep_tmp=args.keep_tmp,
    )


def add_docking_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mut_receptor", default=DEFAULT_MUT_RECEPTOR)
    parser.add_argument("--wt_receptor", default=DEFAULT_WT_RECEPTOR)
    parser.add_argument("--mut_box_center", type=parse_xyz, required=True)
    parser.add_argument("--wt_box_center", type=parse_xyz, required=True)
    parser.add_argument("--mut_box_size", type=parse_xyz, default=(22.5, 22.5, 22.5))
    parser.add_argument("--wt_box_size", type=parse_xyz, default=(22.5, 22.5, 22.5))
    parser.add_argument("--vina_program", default=DEFAULT_VINA_PROGRAM)
    parser.add_argument("--obabel_program", default=DEFAULT_OBABEL_PROGRAM)
    parser.add_argument("--docking_exhaustiveness", type=int, default=1)
    parser.add_argument("--docking_num_modes", type=int, default=10)
    parser.add_argument("--docking_cpu", type=int, default=4)
    parser.add_argument("--timeout_gen3d", type=int, default=30)
    parser.add_argument("--timeout_dock", type=int, default=180)
    parser.add_argument("--keep_tmp", action="store_true")


def read_smiles(args) -> list[tuple[str, str]]:
    rows = []
    if args.input_csv:
        with open(args.input_csv, newline="") as f:
            reader = csv.DictReader(f)
            if args.smiles_col not in (reader.fieldnames or []):
                raise ValueError(f"{args.input_csv} must contain {args.smiles_col!r}")
            for i, row in enumerate(reader):
                smiles = canonicalize(row[args.smiles_col])
                if smiles is not None:
                    rows.append((row.get("name") or str(i), smiles))

    for raw in args.smiles:
        smiles = canonicalize(raw)
        if smiles is not None:
            rows.append((str(len(rows)), smiles))

    if args.include_controls:
        rows.extend(
            [
                ("osimertinib", canonicalize(OSIMERTINIB_SMILES)),
                ("EAI045", canonicalize(EAI045_SMILES)),
            ]
        )
    return [(name, smiles) for name, smiles in rows if smiles is not None]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("smiles", nargs="*")
    parser.add_argument("--input_csv", default=None)
    parser.add_argument("--smiles_col", default="smiles")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--include_controls", action="store_true")
    add_docking_args(parser)
    args = parser.parse_args()

    scorer = build_scorer_from_args(args)
    for name, smiles in read_smiles(args):
        d_mut = scorer.score_mut(smiles)
        d_wt = scorer.score_wt(smiles)
        if d_mut is None or d_wt is None:
            print(f"{name}\t{smiles}\tFAILED")
            continue
        append_docking_row(args.output_csv, smiles, d_mut, d_wt)
        print(f"{name}\t{smiles}\td_mut={d_mut:.3f}\td_wt={d_wt:.3f}\tdelta={d_wt - d_mut:.3f}")


if __name__ == "__main__":
    main()
