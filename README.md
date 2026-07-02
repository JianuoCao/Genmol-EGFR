# GenMol-EGFR

Computational generation and prioritization of fourth-generation EGFR inhibitor candidates for resistant non-small cell lung cancer.

This repository adapts GenMol for EGFR L858R/T790M/C797S inhibitor discovery. The workflow uses SAFE fragment generation, attribution-guided fragment remasking, mutant and wild-type docking, BBB/CNS desirability, QED drug-likeness, and synthetic accessibility to rank candidate molecules.

## Project Scope

Third-generation EGFR inhibitors such as osimertinib depend on covalent engagement of C797. The L858R/T790M/C797S compound mutation can disrupt this mechanism and motivate fourth-generation inhibitors that retain mutant binding while sparing wild-type EGFR. This project implements a reproducible computational workflow for generating and triaging such candidates.

The output should be interpreted as computational prioritization, not experimental evidence of efficacy.

## Workflow

1. Seed ATP-pocket inhibitor fragments from osimertinib, erlotinib, gefitinib, and afatinib.
2. Generate candidate molecules with GenMol SAFE fragment completion and fragment remasking.
3. Rank candidates with an EGFR oracle:
   - mutant docking desirability, `d_aff`
   - wild-type-sparing selectivity, `d_sel`
   - BBB/CNS desirability, `d_bbb`
   - QED drug-likeness, `d_qed`
   - synthetic accessibility desirability, `d_sa`
4. Run first-stage QVina docking for broad screening.
5. Rescore the top candidates with GNINA and ADMET-AI.
6. Triage high-ranking molecules for PAINS, reactive groups, covalent warheads, and ADMET liabilities.

The final oracle score is the geometric mean of the five desirability terms.

## Repository Layout

```text
configs/                         Base GenMol configuration
data/                            Fragment and molecule data used by GenMol
docs/                            Project reports and supporting documents
env/                             Environment setup files
scripts/exps/egfr_lead/          EGFR lead-optimization workflow
scripts/exps/egfr_pmo/           EGFR PMO-style optimization workflow
scripts/exps/pmo/                Original PMO benchmark utilities retained as dependencies
scripts/exps/lead/               Original lead-optimization utilities retained as dependencies
src/genmol/                      GenMol model, sampler, and chemistry utilities
```

## Installation

Create the Python environment from the provided dependency files:

```bash
bash env/setup.sh
```

The core project requires Python 3.10, PyTorch, RDKit, SAFE, PyTDC, Open Babel, and the GenMol dependencies listed in `pyproject.toml` and `env/requirements.txt`.

## External Assets

The repository does not include large model checkpoints or docking binaries. Prepare the following assets before running full experiments:

- GenMol checkpoint, passed with `--model_path`.
- QVina or compatible Vina executable, passed with `--vina_program`.
- Open Babel executable, passed with `--obabel_program`.
- GNINA executable for second-stage rescoring.
- ADMET-AI environment for BBB and safety predictions.
- Prepared mutant and wild-type EGFR receptor PDBQT files.

The default EGFR docking box is centered at `-49.731,-0.039,-18.220` with size `22.5,22.5,22.5`.

## Running the EGFR Workflow

Run EGFR lead optimization with cached docking scores:

```bash
python scripts/exps/egfr_lead/run.py \
  --model_path /path/to/model.ckpt \
  --use_docking \
  --docking_cache scripts/exps/egfr_lead/results/egfr_docking_cache_6lud_meeko_atp_controls.csv \
  --start_mol_idx 0 \
  --sim_thr 0.25
```

Run first-stage real docking when receptor files and docking tools are available:

```bash
python scripts/exps/egfr_lead/run.py \
  --model_path /path/to/model.ckpt \
  --use_docking \
  --real_docking \
  --mut_receptor /path/to/egfr_mut.pdbqt \
  --wt_receptor /path/to/egfr_wt.pdbqt \
  --mut_box_center=-49.731,-0.039,-18.220 \
  --wt_box_center=-49.731,-0.039,-18.220 \
  --docking_exhaustiveness 8
```

Rescore a candidate set with GNINA docking results and ADMET-AI BBB predictions:

```bash
python scripts/exps/egfr_lead/rescore.py \
  --input_csv scripts/exps/egfr_lead/results/egfr_osimertinib_id0_thr0.25_0.csv \
  --output_csv scripts/exps/egfr_lead/results/two_stage/stage2_top100_rescored_exh32_admet_ai.csv \
  --docking_cache scripts/exps/egfr_lead/results/two_stage/stage2_top100_docking_exh32_modes50.csv \
  --bbb_cache scripts/exps/egfr_lead/results/two_stage/stage2_top100_bbb_admet_ai.csv
```

Evaluate an EGFR result file:

```bash
python scripts/exps/egfr_lead/eval.py scripts/exps/egfr_lead/results/egfr_osimertinib_id0_thr0.25_0.csv
```

## Reported Results

The first-stage QVina screen produced 1000 unique candidates. The best first-stage oracle score was `0.6616`, compared with `0.2306` for osimertinib under the same scoring setup.

After GNINA and ADMET-AI rescoring, the top-20 candidate set had a mean score of `0.6270` and a maximum score of `0.7536`. The highest-scoring rescored candidates showed stronger predicted mutant binding and clearer wild-type-sparing trends, but several candidates retained hERG, DILI, solubility, reactive-group, or covalent-warhead risks.

## Key Files

- `scripts/exps/egfr_lead/oracle.py`: EGFR scoring components and docking cache interface.
- `scripts/exps/egfr_lead/run.py`: GenMol-based EGFR lead optimization.
- `scripts/exps/egfr_lead/docking.py`: QVina/Open Babel docking wrapper.
- `scripts/exps/egfr_lead/rescore.py`: GNINA and ADMET-AI based rescoring.
- `scripts/exps/egfr_lead/gnina_validate_csv.py`: GNINA validation utilities.
- `scripts/exps/egfr_lead/results/`: selected cached scores and candidate outputs.

## Attribution

This project builds on GenMol, a masked discrete diffusion model for molecular generation:

```bibtex
@article{lee2025genmol,
  title={GenMol: A Drug Discovery Generalist with Discrete Diffusion},
  author={Lee, Seul and Kreis, Karsten and Veccham, Srimukh Prasad and Liu, Meng and Reidenbach, Danny and Peng, Yuxing and Paliwal, Saee and Nie, Weili and Vahdat, Arash},
  journal={International Conference on Machine Learning},
  year={2025}
}
```
