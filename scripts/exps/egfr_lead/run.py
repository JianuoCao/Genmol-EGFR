import argparse
import csv
import os
import random
import sys
from dataclasses import asdict
from time import time
from typing import Optional

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, QED, RDConfig

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-egfr-lead")
sys.path.append(os.path.realpath("."))
sys.path.append(os.path.realpath("src"))
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))

import sascorer  # noqa: E402
from scripts.exps.egfr_lead.docking import (  # noqa: E402
    DEFAULT_MUT_RECEPTOR,
    DEFAULT_OBABEL_PROGRAM,
    DEFAULT_VINA_PROGRAM,
    DEFAULT_WT_RECEPTOR,
    DockingBox,
    EgfrRealDockingScorer,
    parse_xyz,
)
from scripts.exps.egfr_lead.oracle import (  # noqa: E402
    CsvDockingScorer,
    EgfrOracle,
    ExternalAdmetAiBbbScorer,
    GninaDockingScorer,
)


ROOT_DIR = os.path.dirname(os.path.realpath(__file__))
DEFAULT_CONTROLS = os.path.join(ROOT_DIR, "controls", "atp_pocket_controls.csv")
DEFAULT_RESULTS = os.path.join(ROOT_DIR, "results")
DEFAULT_DOCKING_CACHE = os.path.join(
    DEFAULT_RESULTS,
    "egfr_docking_cache_6lud_meeko_atp_controls.csv",
)
DEFAULT_BOX_CENTER = (-49.731, -0.039, -18.220)


def cut_fragments(smiles: str):
    from genmol.utils.utils_chem import cut

    return cut(smiles)


def canonicalize(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def safe_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name.lower())


def read_controls(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"name", "smiles"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    df = df.copy()
    df["smiles"] = df["smiles"].map(canonicalize)
    df = df.dropna(subset=["smiles"]).reset_index(drop=True)
    if df.empty:
        raise ValueError(f"{path} contains no valid seed SMILES")
    return df


class EgfrLeadOpt:
    def __init__(self, args):
        self.args = args
        random.seed(args.seed)
        np.random.seed(args.seed)
        self.rng = random.Random(args.seed)

        self.controls = read_controls(args.controls_csv)
        self.seed_row = self.controls.iloc[args.start_mol_idx]
        self.start_name = str(self.seed_row["name"])
        self.start_smiles = str(self.seed_row["smiles"])
        # 计算初始的分子的Morgan指纹，用于后续计算与种子分子的相似度
        start_mol = Chem.MolFromSmiles(self.start_smiles)
        self.start_fp = AllChem.GetMorganFingerprintAsBitVect(start_mol, 2, 2048)
        # 构建oracle对象，负责计算分数和其他属性
        self.oracle = self._build_oracle()
        self.start_score = self.oracle.score_components(self.start_smiles).score
        # 根据初始分子生成初始种群，种群中的每个成员是一个片段，片段的初始分数为其来源分子的分数
        self.population = self._build_initial_population()
        self.buffer = {}

        from genmol.sampler import Sampler

        self.sampler = Sampler(args.model_path)
        os.makedirs(args.output_dir, exist_ok=True)
        self.output_csv = args.output_csv or self._default_output_csv()
        print(f"Start seed:\t{self.start_name}\t{self.start_smiles}")
        print(f"Start score:\t{self.start_score:.4f}")
        print(f"Initial population:\t{len(self.population)} fragments")
        print(f"Output:\t{self.output_csv}")

    def _default_output_csv(self):
        base = (
            f"egfr_{safe_name(self.start_name)}_id{self.args.start_mol_idx}_"
            f"thr{self.args.sim_thr}_{self.args.seed}"
        )
        if self.args.remask_strategy != "random":
            temp = str(self.args.attribution_temp).replace(".", "p")
            base += f"_{self.args.remask_strategy}_{self.args.attribution_scorer}_t{temp}"
        return os.path.join(self.args.output_dir, base + ".csv")

    def _build_oracle(self):
        bbb_scorer = None
        fallback_bbb_to_proxy = True
        if self.args.bbb_model == "external_admet_ai":
            if not self.args.bbb_cache:
                raise ValueError("--bbb_cache is required with --bbb_model external_admet_ai")
            bbb_scorer = ExternalAdmetAiBbbScorer(
                self.args.bbb_cache,
                admet_python=self.args.admet_python,
            )
            fallback_bbb_to_proxy = False

        if self.args.gnina_docking:
            # Gnina is the live docking scorer; it manages its own cache internally.
            docking_cache = self.args.docking_cache or os.path.join(
                self.args.output_dir, "egfr_gnina_docking_cache.csv"
            )
            docking_scorer = self._build_gnina_docking_scorer(docking_cache)
        else:
            fallback_docking = self._build_real_docking_scorer() if self.args.real_docking else None
            docking_cache = self.args.docking_cache
            if fallback_docking is not None and docking_cache is None:
                docking_cache = os.path.join(self.args.output_dir, "egfr_docking_cache_run.csv")
            if self.args.use_docking and docking_cache is None:
                docking_cache = DEFAULT_DOCKING_CACHE

            docking_scorer = None
            if docking_cache:
                docking_scorer = CsvDockingScorer(
                    docking_cache,
                    fallback_scorer=fallback_docking,
                    append_on_miss=fallback_docking is not None,
                )

        return EgfrOracle(
            docking_scorer=docking_scorer,
            use_docking=self.args.use_docking,
            bbb_scorer=bbb_scorer,
            fallback_bbb_to_proxy=fallback_bbb_to_proxy,
        )

    def _build_gnina_docking_scorer(self, cache_path: str) -> GninaDockingScorer:
        return GninaDockingScorer(
            cache_path=cache_path,
            mut_receptor=self.args.gnina_mut_receptor,
            wt_receptor=self.args.gnina_wt_receptor,
            center_x=self.args.mut_box_center[0],
            center_y=self.args.mut_box_center[1],
            center_z=self.args.mut_box_center[2],
            size_x=self.args.mut_box_size[0],
            size_y=self.args.mut_box_size[1],
            size_z=self.args.mut_box_size[2],
            exhaustiveness=self.args.gnina_exhaustiveness,
            cnn_scoring=self.args.gnina_cnn_scoring,
            best_by=self.args.gnina_best_by,
            score_by=self.args.gnina_score_by,
            work_dir=os.path.join(self.args.output_dir, "gnina_work"),
        )

    def _build_real_docking_scorer(self):
        return EgfrRealDockingScorer(
            mut_receptor=self.args.mut_receptor,
            wt_receptor=self.args.wt_receptor,
            mut_box=DockingBox(self.args.mut_box_center, self.args.mut_box_size),
            wt_box=DockingBox(self.args.wt_box_center, self.args.wt_box_size),
            vina_program=self.args.vina_program,
            obabel_program=self.args.obabel_program,
            exhaustiveness=self.args.docking_exhaustiveness,
            num_modes=self.args.docking_num_modes,
            cpu=self.args.docking_cpu,
            timeout_gen3d=self.args.timeout_gen3d,
            timeout_dock=self.args.timeout_dock,
            keep_tmp=self.args.keep_docking_tmp,
        )

    def _build_initial_population(self):
        if self.args.seed_mode == "all_controls":
            seed_rows = self.controls
        else:
            seed_rows = self.controls.iloc[[self.args.start_mol_idx]]

        population = []
        for _, row in seed_rows.iterrows():
            score = self.oracle.score_components(row["smiles"]).score
            for frag in cut_fragments(row["smiles"]):
                population.append((score, frag))
        population.sort(reverse=True)
        return population[: self.args.population_size]

    def attach(self, frag1, frag2):
        rxn = AllChem.ReactionFromSmarts("[*:1]-[1*].[1*]-[*:2]>>[*:1]-[*:2]")
        mols = rxn.RunReactants((Chem.MolFromSmiles(frag1), Chem.MolFromSmiles(frag2)))
        if not mols:
            return None
        return mols[self.rng.randrange(len(mols))][0]

    def make_attribution_scorer(self):
        if self.args.remask_strategy == "random":
            return None

        if self.args.attribution_scorer == "oracle":
            return self.oracle

        if self.args.attribution_scorer == "population":
            scores = {}
            for score, frag in self.population:
                scores[frag] = max(score, scores.get(frag, -float("inf")))

            def population_scorer(smiles):
                frag_scores = [scores[f] for f in cut_fragments(smiles) if f in scores]
                return float(np.mean(frag_scores)) if frag_scores else 0.0

            return population_scorer

        def property_scorer(smiles):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return -float("inf")
            qed = QED.qed(mol)
            sa = (10.0 - sascorer.calculateScore(mol)) / 9.0
            if self.args.attribution_scorer == "qed":
                return qed
            if self.args.attribution_scorer == "sa":
                return sa
            return qed * sa

        return property_scorer

    def generate_one(self, attempt_idx, attribution_scorer=None):
        fragments = [frag for _, frag in self.population]
        if len(fragments) < 2:
            return self.start_smiles

        for _ in range(1000):
            frag1, frag2 = self.rng.sample(fragments, 2)
            mol = self.attach(frag1, frag2)
            if mol is None:
                continue
            smiles = Chem.MolToSmiles(mol)

            if attempt_idx >= self.args.warmup:
                smiles = self.sampler.mask_modification(
                    smiles,
                    min_len=self.args.min_genmol_len,
                    gamma=self.args.gamma,
                    remask_strategy=self.args.remask_strategy,
                    scorer=attribution_scorer,
                    attribution_temp=self.args.attribution_temp,
                )
                if smiles is None:
                    continue
                smiles = max(smiles.split("."), key=len)

            can = canonicalize(smiles)
            if can is None:
                continue
            mol = Chem.MolFromSmiles(can)
            num_atoms = mol.GetNumAtoms()
            if self.args.min_mol_size <= num_atoms <= self.args.max_mol_size:
                return can
        return None

    def seed_similarity(self, mol):
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
        return float(DataStructs.TanimotoSimilarity(self.start_fp, fp))

    def score_one(self, smiles):
        can = canonicalize(smiles) if smiles else None
        if can is None:
            return None
        if can in self.buffer:
            return self.buffer[can]

        components = self.oracle.score_components(can)
        mol = Chem.MolFromSmiles(components.smiles)
        row = asdict(components)
        row["seed_name"] = self.start_name
        row["seed_similarity"] = self.seed_similarity(mol) if mol is not None else 0.0
        self.buffer[components.smiles] = row
        return row

    def update_population(self, row):
        if row is None:
            return
        if row["seed_similarity"] < self.args.sim_thr:
            return
        if row["d_qed"] < self.args.min_qed:
            return
        if row["d_sa"] < self.args.min_d_sa:
            return
        if row["score"] <= self.population[-1][0]:
            return

        known = {frag for _, frag in self.population}
        for frag in cut_fragments(row["smiles"]):
            if frag not in known:
                self.population.append((row["score"], frag))
                known.add(frag)
        self.population.sort(reverse=True)
        self.population = self.population[: self.args.population_size]

    def write_header(self, fieldnames):
        with open(self.output_csv, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    def append_rows(self, rows, fieldnames):
        with open(self.output_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            for row in rows:
                writer.writerow(row)

    def log(self, iteration, attempts):
        scores = sorted((row["score"] for row in self.buffer.values()), reverse=True)
        if not scores:
            return
        top10 = float(np.mean(scores[:10]))
        top100 = float(np.mean(scores[:100]))
        print(
            f"[Iter {iteration:03d}] unique={len(self.buffer)} attempts={attempts} "
            f"top1={scores[0]:.4f} top10={top10:.4f} top100={top100:.4f} "
            f"pop_best={self.population[0][0]:.4f}",
            flush=True,
        )

    def run(self):
        start = time()
        max_calls = self.args.max_oracle_calls or self.args.num_gen * self.args.num_iter
        max_attempts = max(max_calls * self.args.max_attempts_per_call, self.args.num_gen)
        fieldnames = None
        attempts = 0

        for iteration in range(1, self.args.num_iter + 1):
            if len(self.buffer) >= max_calls or attempts >= max_attempts:
                break

            generated = []
            attribution_scorer = self.make_attribution_scorer()
            for _ in range(self.args.num_gen):
                attempts += 1
                generated.append(self.generate_one(attempts, attribution_scorer=attribution_scorer))
                if attempts >= max_attempts:
                    break

            rows = []
            seen = set()
            for smiles in generated:
                can = canonicalize(smiles) if smiles else None
                if can is None or can in seen or can in self.buffer:
                    continue
                seen.add(can)
                row = self.score_one(can)
                if row is None:
                    continue
                self.update_population(row)
                rows.append(row)
                if len(self.buffer) >= max_calls:
                    break

            if rows:
                if fieldnames is None:
                    fieldnames = list(rows[0].keys())
                    self.write_header(fieldnames)
                self.append_rows(rows, fieldnames)

            if iteration % self.args.freq_log == 0 or iteration == 1:
                self.log(iteration, attempts)

        if fieldnames is None:
            probe = self.score_one(self.start_smiles)
            fieldnames = list(probe.keys())
            self.write_header(fieldnames)
            self.append_rows([probe], fieldnames)

        print(f"Completed {len(self.buffer)} unique oracle calls")
        print(f"Results: {self.output_csv}")
        print(f"Elapsed: {(time() - start) / 60:.2f} min")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model_path", default="../genmol-0/ckpts/model.ckpt")
    parser.add_argument("--controls_csv", default=DEFAULT_CONTROLS)
    parser.add_argument("-i", "--start_mol_idx", type=int, default=0)
    parser.add_argument("--seed_mode", choices=["selected", "all_controls"], default="selected")
    parser.add_argument("-d", "--sim_thr", type=float, default=0.25)
    parser.add_argument("-s", "--seed", type=int, default=0)
    parser.add_argument("--output_dir", default=DEFAULT_RESULTS)
    parser.add_argument("--output_csv", default=None)
    parser.add_argument("--num_gen", type=int, default=32)
    parser.add_argument("--num_iter", type=int, default=10)
    parser.add_argument("--max_oracle_calls", type=int, default=None)
    parser.add_argument("--max_attempts_per_call", type=int, default=50)
    parser.add_argument("--freq_log", type=int, default=1)
    parser.add_argument("--population_size", type=int, default=100)
    parser.add_argument("--min_mol_size", type=int, default=20)
    parser.add_argument("--max_mol_size", type=int, default=55)
    parser.add_argument("--min_qed", type=float, default=0.25)
    parser.add_argument("--min_d_sa", type=float, default=0.25)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--min_genmol_len", type=int, default=50)
    parser.add_argument("--gamma", type=float, default=0.0)
    parser.add_argument("--remask_strategy", choices=["random", "attribution"], default="random")
    parser.add_argument(
        "--attribution_scorer",
        choices=["qed", "sa", "combined", "population", "oracle"],
        default="population",
    )
    parser.add_argument("--attribution_temp", type=float, default=0.5)
    parser.add_argument("--use_docking", action="store_true")
    parser.add_argument("--docking_cache", default=None)
    parser.add_argument("--real_docking", action="store_true")
    parser.add_argument("--gnina_docking", action="store_true",
                        help="Use gnina (CNN-augmented) as the live docking scorer instead of QVina")
    parser.add_argument("--mut_receptor", default=DEFAULT_MUT_RECEPTOR)
    parser.add_argument("--wt_receptor", default=DEFAULT_WT_RECEPTOR)
    parser.add_argument("--mut_box_center", type=parse_xyz, default=DEFAULT_BOX_CENTER)
    parser.add_argument("--wt_box_center", type=parse_xyz, default=DEFAULT_BOX_CENTER)
    parser.add_argument("--mut_box_size", type=parse_xyz, default=(22.5, 22.5, 22.5))
    parser.add_argument("--wt_box_size", type=parse_xyz, default=(22.5, 22.5, 22.5))
    parser.add_argument("--vina_program", default=DEFAULT_VINA_PROGRAM)
    parser.add_argument("--obabel_program", default=DEFAULT_OBABEL_PROGRAM)
    parser.add_argument("--docking_exhaustiveness", type=int, default=1)
    parser.add_argument("--docking_num_modes", type=int, default=10)
    parser.add_argument("--docking_cpu", type=int, default=4)
    parser.add_argument("--timeout_gen3d", type=int, default=30)
    parser.add_argument("--timeout_dock", type=int, default=180)
    parser.add_argument("--keep_docking_tmp", action="store_true")
    # Gnina-specific options (used when --gnina_docking is set)
    _GNINA_ROOT = os.path.join(os.path.dirname(os.path.realpath(__file__)), "docking", "prepared")
    parser.add_argument("--gnina_mut_receptor",
                        default=os.path.join(_GNINA_ROOT, "egfr_mut_6lud_triple_clean.pdb"))
    parser.add_argument("--gnina_wt_receptor",
                        default=os.path.join(_GNINA_ROOT, "egfr_wt_6lud_backmutant.pdb"))
    parser.add_argument("--gnina_exhaustiveness", type=int, default=4,
                        help="Gnina exhaustiveness (default 4; use 8+ for higher accuracy)")
    parser.add_argument("--gnina_cnn_scoring", default="rescore",
                        choices=["none", "rescore", "refinement", "metrorescore",
                                 "metrorefine", "all"])
    parser.add_argument("--gnina_best_by", default="cnn_pose",
                        choices=["affinity", "cnn_pose", "cnn_affinity"],
                        help="Which gnina score to use for pose selection")
    parser.add_argument("--gnina_score_by", default="affinity",
                        choices=["affinity", "cnn_affinity"],
                        help="Which gnina score to return to the oracle (affinity keeps "
                             "compatibility with oracle desirability thresholds)")
    parser.add_argument("--bbb_model", choices=["proxy", "external_admet_ai"], default="proxy")
    parser.add_argument("--bbb_cache", default=None)
    parser.add_argument("--admet_python", default="/home/zhangxs/anaconda3/envs/admet-ai/bin/python")
    args = parser.parse_args()

    controls = read_controls(args.controls_csv)
    if args.start_mol_idx >= len(controls):
        raise ValueError(f"--start_mol_idx must be < {len(controls)} for {args.controls_csv}")
    if args.real_docking or args.gnina_docking:
        args.use_docking = True
    EgfrLeadOpt(args).run()


if __name__ == "__main__":
    main()
