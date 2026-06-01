import argparse
import csv
import math
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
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
