import argparse
import csv
import hashlib
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Protocol

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED, RDConfig

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # noqa: E402

RDLogger.DisableLog("rdApp.*")


OSIMERTINIB_SMILES = "COc1cc(N(C)CCN(C)C)c(NC(=O)C=C)cc1Nc2nccc(n2)c3cn(C)c4ccccc34"
EAI045_SMILES = "O=C(Nc1cccc(F)c1)c1ccccc1Nc1nccc(-c2cccnc2)n1"


class DockingScorer(Protocol):
    """Docking interface used by EgfrOracle.

    Scores should follow docking convention: more negative means stronger binding.
    """

    def score_mut(self, smiles: str) -> Optional[float]:
        ...

    def score_wt(self, smiles: str) -> Optional[float]:
        ...


class BbbScorer(Protocol):
    def score(self, smiles: str) -> Optional[float]:
        ...


class NoDockingScorer:
    """Placeholder scorer for developing non-docking oracle components first."""

    def score_mut(self, smiles: str) -> Optional[float]:
        return None

    def score_wt(self, smiles: str) -> Optional[float]:
        return None


class ExternalAdmetAiBbbScorer:
    """Predict missing BBB scores by calling ADMET-AI from a separate environment."""

    def __init__(
        self,
        cache_path: str,
        admet_python: str = "/home/zhangxs/anaconda3/envs/admet-ai/bin/python",
        predictor_script: Optional[str] = None,
    ):
        self.cache_path = cache_path
        self.admet_python = admet_python
        self.predictor_script = predictor_script or os.path.join(
            os.path.dirname(os.path.realpath(__file__)),
            "predict_bbb_admet_ai.py",
        )
        self.scores: dict[str, float] = {}
        self._load_cache_if_present()

    def score(self, smiles: str) -> Optional[float]:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        key = Chem.MolToSmiles(mol)
        if key not in self.scores:
            self.scores[key] = self._predict_one(key)
            self._append(key, self.scores[key])
        return self.scores[key]

    def _load_cache_if_present(self) -> None:
        if not os.path.exists(self.cache_path):
            return

        with open(self.cache_path, newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                return
            columns = {name.lower(): name for name in reader.fieldnames}
            smiles_col = columns.get("smiles")
            score_col = columns.get("d_bbb") or columns.get("bbb_martins") or columns.get("bbb")
            if smiles_col is None or score_col is None:
                raise ValueError(f"{self.cache_path} must contain smiles and d_bbb columns")

            for row in reader:
                mol = Chem.MolFromSmiles(row[smiles_col])
                if mol is None:
                    continue
                try:
                    self.scores[Chem.MolToSmiles(mol)] = clip01(float(row[score_col]))
                except (TypeError, ValueError):
                    continue

    def _predict_one(self, smiles: str) -> float:
        with tempfile.TemporaryDirectory() as tmpdir:
            input_csv = os.path.join(tmpdir, "input.csv")
            output_csv = os.path.join(tmpdir, "output.csv")
            with open(input_csv, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["smiles"])
                writer.writeheader()
                writer.writerow({"smiles": smiles})

            cmd = [
                self.admet_python,
                self.predictor_script,
                "--input_csv",
                input_csv,
                "--output_csv",
                output_csv,
                "--batch_size",
                "1",
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(
                    "ADMET-AI BBB prediction failed.\n"
                    f"Command: {' '.join(cmd)}\n"
                    f"stdout:\n{result.stdout}\n"
                    f"stderr:\n{result.stderr}"
                )

            with open(output_csv, newline="") as f:
                rows = list(csv.DictReader(f))
            if not rows:
                raise RuntimeError(f"ADMET-AI produced no BBB score for {smiles}")
            return clip01(float(rows[0]["d_bbb"]))

    def _append(self, smiles: str, score: float) -> None:
        folder = os.path.dirname(self.cache_path)
        if folder:
            os.makedirs(folder, exist_ok=True)

        needs_header = not os.path.exists(self.cache_path) or os.path.getsize(self.cache_path) == 0
        with open(self.cache_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["smiles", "d_bbb"])
            if needs_header:
                writer.writeheader()
            writer.writerow({"smiles": smiles, "d_bbb": score})


class TableDockingScorer:
    """Deterministic docking scorer for tests and cached docking results."""

    def __init__(self, scores: dict[str, tuple[float, float]]):
        self.scores = {}
        for smiles, score_pair in scores.items():
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            self.scores[Chem.MolToSmiles(mol)] = score_pair

    def score_mut(self, smiles: str) -> Optional[float]:
        score_pair = self._score_pair(smiles)
        return score_pair[0] if score_pair is not None else None

    def score_wt(self, smiles: str) -> Optional[float]:
        score_pair = self._score_pair(smiles)
        return score_pair[1] if score_pair is not None else None

    def _score_pair(self, smiles: str) -> Optional[tuple[float, float]]:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return self.scores.get(Chem.MolToSmiles(mol))


class CsvDockingScorer:
    """Read docking scores from CSV, optionally filling misses with a fallback scorer.

    The CSV must contain SMILES plus mutant/WT docking columns. Column names are
    accepted case-insensitively for: smiles, d_mut, d_wt.
    """

    def __init__(
        self,
        csv_path: str,
        fallback_scorer: Optional[DockingScorer] = None,
        append_on_miss: bool = True,
    ):
        self.csv_path = csv_path
        self.fallback_scorer = fallback_scorer
        self.append_on_miss = append_on_miss
        self.scores: dict[str, tuple[float, float]] = {}
        self._load()

    def score_mut(self, smiles: str) -> Optional[float]:
        score_pair = self._score_pair(smiles)
        return score_pair[0] if score_pair is not None else None

    def score_wt(self, smiles: str) -> Optional[float]:
        score_pair = self._score_pair(smiles)
        return score_pair[1] if score_pair is not None else None

    def _load(self) -> None:
        if not os.path.exists(self.csv_path):
            return

        with open(self.csv_path, newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                return

            columns = {name.lower(): name for name in reader.fieldnames}
            smiles_col = columns.get("smiles")
            d_mut_col = columns.get("d_mut")
            d_wt_col = columns.get("d_wt")
            if smiles_col is None or d_mut_col is None or d_wt_col is None:
                raise ValueError(f"{self.csv_path} must contain smiles,d_mut,d_wt columns")

            for row in reader:
                key = self._canonicalize(row[smiles_col])
                if key is None:
                    continue
                try:
                    self.scores[key] = (float(row[d_mut_col]), float(row[d_wt_col]))
                except (TypeError, ValueError):
                    continue

    def _score_pair(self, smiles: str) -> Optional[tuple[float, float]]:
        key = self._canonicalize(smiles)
        if key is None:
            return None

        if key in self.scores:
            return self.scores[key]

        if self.fallback_scorer is None:
            return None

        d_mut = self.fallback_scorer.score_mut(key)
        d_wt = self.fallback_scorer.score_wt(key)
        if d_mut is None or d_wt is None:
            return None

        score_pair = (float(d_mut), float(d_wt))
        self.scores[key] = score_pair
        if self.append_on_miss:
            self._append(key, score_pair)
        return score_pair

    def _append(self, smiles: str, score_pair: tuple[float, float]) -> None:
        folder = os.path.dirname(self.csv_path)
        if folder:
            os.makedirs(folder, exist_ok=True)

        needs_header = not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if needs_header:
                writer.writerow(["smiles", "d_mut", "d_wt"])
            writer.writerow([smiles, score_pair[0], score_pair[1]])

    def _canonicalize(self, smiles: str) -> Optional[str]:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol)


@dataclass
class EgfrOracleComponents:
    smiles: str
    score: float
    d_aff: float
    d_sel: float
    d_bbb: float
    d_qed: float
    d_sa: float
    d_mut: Optional[float]
    d_wt: Optional[float]
    delta_d: Optional[float]
    qed: float
    sa: float
    cns_mpo_proxy: float
    mw: float
    logp: float
    tpsa: float
    hbd: int


def clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def linear_high_good(value: float, zero_at: float, one_at: float) -> float:
    if one_at == zero_at:
        raise ValueError("one_at and zero_at must differ")
    return clip01((value - zero_at) / (one_at - zero_at))


def linear_low_good(value: float, one_at: float, zero_at: float) -> float:
    if one_at == zero_at:
        raise ValueError("one_at and zero_at must differ")
    return clip01((zero_at - value) / (zero_at - one_at))


def gaussian_desirability(value: float, mu: float, sigma: float) -> float:
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return math.exp(-0.5 * ((value - mu) / sigma) ** 2)


def geometric_mean(values: list[float], eps: float = 1e-12) -> float:
    values = [clip01(v) for v in values]
    if not values:
        return 0.0
    if any(v <= 0 for v in values):
        return 0.0
    return float(math.exp(sum(math.log(max(v, eps)) for v in values) / len(values)))


def sa_desirability(sa_score: float) -> float:
    """Map Ertl SA score to [0, 1]; <=4 is good, >=6 is poor."""
    return linear_low_good(sa_score, one_at=4.0, zero_at=6.0)


def cns_mpo_proxy(mol: Chem.Mol) -> float:
    """Small RDKit-only CNS/BBB proxy.

    This is intentionally not the full CNS-MPO because pKa/clogD need extra models.
    It is a cheap first-pass proxy for the oracle plumbing:
    lower MW/TPSA/HBD help BBB, while logP is best in a moderate range.
    """
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    hbd = Descriptors.NumHDonors(mol)

    mw_score = linear_low_good(mw, one_at=360.0, zero_at=500.0)
    tpsa_score = linear_low_good(tpsa, one_at=70.0, zero_at=110.0)
    hbd_score = linear_low_good(hbd, one_at=1.0, zero_at=4.0)
    logp_score = gaussian_desirability(logp, mu=3.0, sigma=1.5)
    return geometric_mean([mw_score, tpsa_score, hbd_score, logp_score])


class GninaDockingScorer:
    """Live gnina docking scorer implementing DockingScorer, with CSV caching.

    Returned scores are raw Vina-style affinities in kcal/mol (more negative =
    stronger binding), matching the oracle's desirability thresholds.
    Use score_by='cnn_affinity' to use the CNN affinity score instead.

    Results are cached in a CSV (smiles, d_mut, d_wt) so re-docking is skipped
    on subsequent calls or across runs.
    """

    _ROOT = Path(__file__).resolve().parents[3]
    _DEFAULT_GNINA = str(_ROOT / "tools" / "gnina" / "gnina")
    _DEFAULT_OBABEL = "/home/zhangxs/anaconda3/envs/genmol/bin/obabel"
    _DEFAULT_NVIDIA_LIB_ROOT = (
        "/home/zhangxs/anaconda3/envs/genmol/lib/python3.10/site-packages/nvidia"
    )
    _DEFAULT_MUT_RECEPTOR = str(
        _ROOT / "scripts/exps/egfr_lead/docking/prepared/egfr_mut_6lud_triple_clean.pdb"
    )
    _DEFAULT_WT_RECEPTOR = str(
        _ROOT / "scripts/exps/egfr_lead/docking/prepared/egfr_wt_6lud_backmutant.pdb"
    )

    def __init__(
        self,
        cache_path: str,
        mut_receptor: Optional[str] = None,
        wt_receptor: Optional[str] = None,
        center_x: float = -49.731,
        center_y: float = -0.039,
        center_z: float = -18.220,
        size_x: float = 22.5,
        size_y: float = 22.5,
        size_z: float = 22.5,
        gnina_bin: Optional[str] = None,
        obabel_bin: Optional[str] = None,
        nvidia_lib_root: Optional[str] = None,
        exhaustiveness: int = 8,
        cnn_scoring: str = "rescore",
        num_modes: int = 9,
        best_by: str = "cnn_pose",
        score_by: str = "affinity",
        work_dir: Optional[str] = None,
        seed: int = 1,
        gen3d_timeout: int = 120,
        gnina_timeout: int = 600,
    ):
        self.cache_path = cache_path
        self.mut_receptor = Path(mut_receptor or self._DEFAULT_MUT_RECEPTOR)
        self.wt_receptor = Path(wt_receptor or self._DEFAULT_WT_RECEPTOR)
        self.center_x = center_x
        self.center_y = center_y
        self.center_z = center_z
        self.size_x = size_x
        self.size_y = size_y
        self.size_z = size_z
        self.gnina_bin = gnina_bin or self._DEFAULT_GNINA
        self.obabel_bin = obabel_bin or self._DEFAULT_OBABEL
        self.nvidia_lib_root = Path(nvidia_lib_root or self._DEFAULT_NVIDIA_LIB_ROOT)
        self.exhaustiveness = exhaustiveness
        self.cnn_scoring = cnn_scoring
        self.num_modes = num_modes
        self.best_by = best_by
        self.score_by = score_by
        self.work_dir = Path(work_dir) if work_dir else Path(cache_path).parent / "gnina_work"
        self.seed = seed
        self.gen3d_timeout = gen3d_timeout
        self.gnina_timeout = gnina_timeout
        self.scores: dict[str, tuple[float, float]] = {}
        self._load_cache()

    # ------------------------------------------------------------------
    # DockingScorer protocol
    # ------------------------------------------------------------------

    def score_mut(self, smiles: str) -> Optional[float]:
        pair = self._score_pair(smiles)
        return pair[0] if pair is not None else None

    def score_wt(self, smiles: str) -> Optional[float]:
        pair = self._score_pair(smiles)
        return pair[1] if pair is not None else None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _score_pair(self, smiles: str) -> Optional[tuple[float, float]]:
        key = self._canonicalize(smiles)
        if key is None:
            return None
        if key in self.scores:
            return self.scores[key]
        pair = self._dock(key)
        if pair is None:
            return None
        self.scores[key] = pair
        self._append(key, pair)
        return pair

    def _dock(self, smiles: str) -> Optional[tuple[float, float]]:
        lig_dir = self.work_dir / "ligands"
        pose_dir = self.work_dir / "poses"
        log_dir = self.work_dir / "logs"
        for d in (lig_dir, pose_dir, log_dir):
            d.mkdir(parents=True, exist_ok=True)

        name = hashlib.md5(smiles.encode()).hexdigest()[:12]
        ligand_sdf = lig_dir / f"{name}.sdf"

        if not ligand_sdf.exists():
            cmd = [self.obabel_bin, f"-:{smiles}", "--gen3D", "-O", str(ligand_sdf)]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=self.gen3d_timeout)
            if result.returncode != 0:
                print(f"GninaDockingScorer: obabel failed for {smiles}: {result.stderr[:200]}")
                return None

        env = os.environ.copy()
        lib_path = self._nvidia_lib_path()
        if lib_path:
            current = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{lib_path}:{current}" if current else lib_path

        scores: dict[str, float] = {}
        for receptor_name, receptor in [("mut", self.mut_receptor), ("wt", self.wt_receptor)]:
            pose_sdf = pose_dir / f"{name}_{receptor_name}.sdf"
            log_path = log_dir / f"{name}_{receptor_name}.log"
            cmd = [
                self.gnina_bin,
                "-r", str(receptor),
                "-l", str(ligand_sdf),
                "--center_x", str(self.center_x),
                "--center_y", str(self.center_y),
                "--center_z", str(self.center_z),
                "--size_x", str(self.size_x),
                "--size_y", str(self.size_y),
                "--size_z", str(self.size_z),
                "--cnn_scoring", self.cnn_scoring,
                "--num_modes", str(self.num_modes),
                "--exhaustiveness", str(self.exhaustiveness),
                "--seed", str(self.seed),
                "-o", str(pose_sdf),
            ]
            result = subprocess.run(
                cmd, capture_output=True, text=True, env=env, timeout=self.gnina_timeout
            )
            log_path.write_text(
                "CMD: " + " ".join(cmd) + "\n\nSTDOUT:\n" + result.stdout + "\nSTDERR:\n" + result.stderr
            )
            if result.returncode != 0:
                print(f"GninaDockingScorer: gnina failed for {receptor_name} {smiles}: see {log_path}")
                return None
            rows = self._parse_gnina_table(result.stdout + "\n" + result.stderr)
            best = self._best_pose(rows)
            if best is None:
                print(f"GninaDockingScorer: no gnina poses for {receptor_name} {smiles}")
                return None
            scores[receptor_name] = best[self.score_by]

        if "mut" not in scores or "wt" not in scores:
            return None
        return (scores["mut"], scores["wt"])

    def _parse_gnina_table(self, stdout: str) -> list[dict[str, float]]:
        rows: list[dict[str, float]] = []
        in_table = False
        for line in stdout.splitlines():
            stripped = line.strip()
            if stripped.startswith("-----+"):
                in_table = True
                continue
            if not in_table:
                continue
            match = re.match(
                r"^(\d+)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+"
                r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)",
                stripped,
            )
            if match is None:
                if rows:
                    break
                continue
            rows.append({
                "mode": float(match.group(1)),
                "affinity": float(match.group(2)),
                "intramol": float(match.group(3)),
                "cnn_pose": float(match.group(4)),
                "cnn_affinity": float(match.group(5)),
            })
        return rows

    def _best_pose(self, rows: list[dict[str, float]]) -> Optional[dict[str, float]]:
        if not rows:
            return None
        if self.best_by == "affinity":
            return min(rows, key=lambda r: r["affinity"])
        if self.best_by == "cnn_pose":
            return max(rows, key=lambda r: r["cnn_pose"])
        if self.best_by == "cnn_affinity":
            return max(rows, key=lambda r: r["cnn_affinity"])
        raise ValueError(f"unknown best_by: {self.best_by}")

    def _nvidia_lib_path(self) -> str:
        if not self.nvidia_lib_root.exists():
            return ""
        return ":".join(str(p) for p in self.nvidia_lib_root.rglob("lib") if p.is_dir())

    def _load_cache(self) -> None:
        if not os.path.exists(self.cache_path):
            return
        with open(self.cache_path, newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                return
            columns = {n.lower(): n for n in reader.fieldnames}
            smiles_col = columns.get("smiles")
            d_mut_col = columns.get("d_mut")
            d_wt_col = columns.get("d_wt")
            if not all([smiles_col, d_mut_col, d_wt_col]):
                return
            for row in reader:
                key = self._canonicalize(row[smiles_col])
                if key is None:
                    continue
                try:
                    self.scores[key] = (float(row[d_mut_col]), float(row[d_wt_col]))
                except (TypeError, ValueError):
                    continue

    def _append(self, smiles: str, pair: tuple[float, float]) -> None:
        folder = os.path.dirname(self.cache_path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        needs_header = not os.path.exists(self.cache_path) or os.path.getsize(self.cache_path) == 0
        with open(self.cache_path, "a", newline="") as f:
            writer = csv.writer(f)
            if needs_header:
                writer.writerow(["smiles", "d_mut", "d_wt"])
            writer.writerow([smiles, pair[0], pair[1]])

    def _canonicalize(self, smiles: str) -> Optional[str]:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol)


class EgfrOracle:
    def __init__(
        self,
        docking_scorer: Optional[DockingScorer] = None,
        use_docking: bool = False,
        bbb_scorer: Optional[BbbScorer] = None,
        fallback_bbb_to_proxy: bool = True,
    ):
        self.docking_scorer = docking_scorer or NoDockingScorer()
        self.use_docking = use_docking
        self.bbb_scorer = bbb_scorer
        self.fallback_bbb_to_proxy = fallback_bbb_to_proxy

    def __call__(self, smiles: str) -> float:
        return self.score_components(smiles).score

    def score_components(self, smiles: str) -> EgfrOracleComponents:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return self._invalid(smiles)

        canonical_smiles = Chem.MolToSmiles(mol)
        qed = float(QED.qed(mol))
        sa = float(sascorer.calculateScore(mol))
        bbb = self._score_bbb(canonical_smiles, mol)

        d_mut = self.docking_scorer.score_mut(canonical_smiles)
        d_wt = self.docking_scorer.score_wt(canonical_smiles)

        if d_mut is None:
            d_aff = 1.0 if not self.use_docking else 0.0
        else:
            d_aff = linear_low_good(d_mut, one_at=-10.0, zero_at=-7.0)

        if d_mut is None or d_wt is None:
            d_sel = 1.0 if not self.use_docking else 0.0
            delta_d = None
        else:
            delta_d = d_wt - d_mut
            d_sel = linear_high_good(delta_d, zero_at=0.0, one_at=2.0)

        d_qed = qed
        d_sa = sa_desirability(sa)
        score = geometric_mean([d_aff, d_sel, bbb, d_qed, d_sa])

        return EgfrOracleComponents(
            smiles=canonical_smiles,
            score=score,
            d_aff=d_aff,
            d_sel=d_sel,
            d_bbb=bbb,
            d_qed=d_qed,
            d_sa=d_sa,
            d_mut=d_mut,
            d_wt=d_wt,
            delta_d=delta_d,
            qed=qed,
            sa=sa,
            cns_mpo_proxy=bbb,
            mw=float(Descriptors.MolWt(mol)),
            logp=float(Descriptors.MolLogP(mol)),
            tpsa=float(Descriptors.TPSA(mol)),
            hbd=int(Descriptors.NumHDonors(mol)),
        )

    def _score_bbb(self, smiles: str, mol: Chem.Mol) -> float:
        if self.bbb_scorer is not None:
            score = self.bbb_scorer.score(smiles)
            if score is not None:
                return clip01(score)
        if self.fallback_bbb_to_proxy:
            return cns_mpo_proxy(mol)
        return 0.0

    def _invalid(self, smiles: str) -> EgfrOracleComponents:
        return EgfrOracleComponents(
            smiles=smiles,
            score=0.0,
            d_aff=0.0,
            d_sel=0.0,
            d_bbb=0.0,
            d_qed=0.0,
            d_sa=0.0,
            d_mut=None,
            d_wt=None,
            delta_d=None,
            qed=0.0,
            sa=10.0,
            cns_mpo_proxy=0.0,
            mw=0.0,
            logp=0.0,
            tpsa=0.0,
            hbd=0,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("smiles", nargs="*", default=[OSIMERTINIB_SMILES, EAI045_SMILES])
    args = parser.parse_args()

    oracle = EgfrOracle(use_docking=False)
    for smiles in args.smiles:
        components = oracle.score_components(smiles)
        print(asdict(components))


if __name__ == "__main__":
    main()
