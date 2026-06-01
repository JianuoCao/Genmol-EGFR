import argparse
import csv
import os
import random
import sys
from dataclasses import asdict
from time import time

import numpy as np
import pandas as pd
import yaml
from easydict import EasyDict
from rdkit import Chem
from rdkit.Chem import AllChem

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-egfr")

sys.path.append(os.path.realpath("."))

from genmol.sampler import Sampler
from genmol.utils.utils_chem import cut
from scripts.exps.egfr_pmo.docking import (
    DEFAULT_MUT_RECEPTOR,
    DEFAULT_OBABEL_PROGRAM,
    DEFAULT_VINA_PROGRAM,
    DEFAULT_WT_RECEPTOR,
    DockingBox,
    EgfrRealDockingScorer,
    parse_xyz,
)
from scripts.exps.egfr_pmo.oracle import CsvDockingScorer, EgfrOracle, ExternalAdmetAiBbbScorer


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))


class EgfrPmoRunner:
    def __init__(self, args, config):
        self.args = args
        self.config = EasyDict(config)
        self.rng = random.Random(args.seed)
        random.seed(args.seed)
        np.random.seed(args.seed)

        self.oracle = self._build_oracle()
        self.sampler = Sampler(self.config.model_path)
        self.population = self._load_initial_population()
        self.buffer = {}
        self.iter = 0

        os.makedirs(args.output_dir, exist_ok=True)
        self.output_csv = args.output_csv or os.path.join(args.output_dir, f"egfr_pmo_seed{args.seed}.csv")

    def _build_oracle(self):
        if self.args.bbb_model == "external_admet_ai":
            if not self.args.bbb_cache:
                raise ValueError("--bbb_cache is required when --bbb_model external_admet_ai")
            bbb_scorer = ExternalAdmetAiBbbScorer(
                self.args.bbb_cache,
                admet_python=self.args.admet_python,
            )
            fallback_bbb_to_proxy = False
        else:
            bbb_scorer = None
            fallback_bbb_to_proxy = True
        fallback_docking = self._build_real_docking_scorer() if self.args.real_docking else None
        docking_cache = self.args.docking_cache
        if fallback_docking is not None and docking_cache is None:
            docking_cache = os.path.join(self.args.output_dir, "egfr_docking_cache.csv")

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
        return EgfrOracle(
            use_docking=self.args.use_docking,
            bbb_scorer=bbb_scorer,
            fallback_bbb_to_proxy=fallback_bbb_to_proxy,
        )

    def _build_real_docking_scorer(self):
        if self.args.mut_box_center is None or self.args.wt_box_center is None:
            raise ValueError("--real_docking requires --mut_box_center and --wt_box_center")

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

    def _load_initial_population(self):
        df = pd.read_csv(self.args.vocab_path).iloc[: self.config.population_size]
        return list(zip(df["score"], df["frag"]))

    def attach(self, frag1, frag2):
        rxn = AllChem.ReactionFromSmarts("[*:1]-[1*].[1*]-[*:2]>>[*:1]-[*:2]")
        mols = rxn.RunReactants((Chem.MolFromSmiles(frag1), Chem.MolFromSmiles(frag2)))
        if not mols:
            return None
        return mols[self.rng.randrange(len(mols))][0]

    def generate(self):
        fragments = [frag for _, frag in self.population]
        for _ in range(1000):
            frag1, frag2 = self.rng.sample(fragments, 2)
            mol = self.attach(frag1, frag2)
            if mol is None:
                continue

            smiles = Chem.MolToSmiles(mol)
            if self.iter > self.config.warmup:
                smiles = self.sampler.mask_modification(
                    smiles,
                    gamma=self.config.gamma,
                    remask_strategy=self.args.remask_strategy,
                    scorer=self.oracle,
                    attribution_temp=self.args.attribution_temp,
                )
                if smiles is None:
                    continue
                smiles = max(smiles.split("."), key=len)

            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            num_atoms = mol.GetNumAtoms()
            if self.config.min_mol_size <= num_atoms <= self.config.max_mol_size:
                return Chem.MolToSmiles(mol)
        return None

    def score(self, smiles):
        if smiles is None:
            return None
        components = self.oracle.score_components(smiles)
        if components.smiles in self.buffer:
            return self.buffer[components.smiles]
        self.buffer[components.smiles] = components
        return components

    def update_population(self, components):
        if components is None or components.score <= self.population[-1][0]:
            return
        known_frags = {frag for _, frag in self.population}
        for frag in cut(components.smiles):
            if frag not in known_frags:
                self.population.append((components.score, frag))
        self.population.sort(reverse=True)
        self.population = self.population[: self.config.population_size]

    def write_header(self):
        with open(self.output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(self.oracle.score_components("CCO")).keys()))
            writer.writeheader()

    def append_result(self, components):
        with open(self.output_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(components).keys()))
            writer.writerow(asdict(components))

    def log(self):
        scores = sorted((c.score for c in self.buffer.values()), reverse=True)
        top1 = scores[0]
        top10 = float(np.mean(scores[:10]))
        top100 = float(np.mean(scores[:100]))
        print(
            f"{len(self.buffer)}/{self.args.max_oracle_calls} | "
            f"top1={top1:.3f} top10={top10:.3f} top100={top100:.3f}"
        )

    def run(self):
        start = time()
        self.write_header()
        attempts = 0
        max_attempts = max(self.args.max_oracle_calls * 50, 1000)

        while len(self.buffer) < self.args.max_oracle_calls and attempts < max_attempts:
            self.iter = attempts
            attempts += 1
            components = self.score(self.generate())
            if components is None:
                continue

            self.update_population(components)
            self.append_result(components)

            if len(self.buffer) % self.args.freq_log == 0:
                self.log()

        if len(self.buffer) < self.args.max_oracle_calls:
            print(f"Stopped after {attempts} attempts with {len(self.buffer)} unique scored molecules")
        else:
            print(f"Completed {len(self.buffer)} oracle calls")
        print(f"Results: {self.output_csv}")
        print(f"Elapsed: {(time() - start) / 60:.2f} min")


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", default="repro_configs/pmo_qed_baseline.yaml")
    parser.add_argument("--vocab_path", default="scripts/exps/pmo/vocab/osimertinib_mpo.csv")
    parser.add_argument("--output_dir", default="scripts/exps/egfr/results")
    parser.add_argument("--output_csv", default=None)
    parser.add_argument("--max_oracle_calls", type=int, default=50)
    parser.add_argument("--freq_log", type=int, default=10)
    parser.add_argument("-s", "--seed", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--use_docking", action="store_true")
    parser.add_argument("--docking_cache", default=None)
    parser.add_argument("--real_docking", action="store_true")
    parser.add_argument("--mut_receptor", default=DEFAULT_MUT_RECEPTOR)
    parser.add_argument("--wt_receptor", default=DEFAULT_WT_RECEPTOR)
    parser.add_argument("--mut_box_center", type=parse_xyz, default=None)
    parser.add_argument("--wt_box_center", type=parse_xyz, default=None)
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
    parser.add_argument(
        "--bbb_model",
        choices=["proxy", "external_admet_ai"],
        default="proxy",
    )
    parser.add_argument("--bbb_cache", default=None)
    parser.add_argument("--admet_python", default="/home/zhangxs/anaconda3/envs/admet-ai/bin/python")
    parser.add_argument("--remask_strategy", choices=["random", "attribution"], default="random")
    parser.add_argument("--attribution_temp", type=float, default=0.0)
    args = parser.parse_args()

    config = load_config(args.config)
    config["warmup"] = args.warmup
    EgfrPmoRunner(args, config).run()


if __name__ == "__main__":
    main()
