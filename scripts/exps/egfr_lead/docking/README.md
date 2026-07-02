EGFR docking assets live here.

Required receptor files:

- `egfr_mut.pdbqt`: EGFR L858R/T790M/C797S receptor.
- `egfr_wt.pdbqt`: wild-type EGFR receptor.

Both receptors should be prepared consistently: remove irrelevant waters,
add hydrogens, assign charges/protonation, and convert to PDBQT. The docking
box should be centered on the ATP/hinge pocket, usually from the reference
co-crystal ligand coordinates.

Current prepared structures:

- Mutant source: `raw/6LUD.pdb`; reference ligand `YY3`; box center `-49.731,-0.039,-18.220`.
- WT source: `raw/6LUD.pdb` backmutated to a WT-like receptor in the same
  coordinate frame. The original `raw/1M17.pdb` was used only as a side-chain
  donor for WT residues.
- Current box center for both mutant and WT-like receptors:
  `-49.731,-0.039,-18.220`.
- Prepared receptors: `egfr_mut.pdbqt`, `egfr_wt.pdbqt`.
- Clean PDB and reference ligands are under `prepared/`.

Backmutant construction:

```bash
/home/zhangxs/anaconda3/envs/genmol/bin/python \
  scripts/exps/egfr_lead/build_6lud_backmutants.py
```

This writes:

- `prepared/egfr_mut_6lud_triple_clean.pdb`: 6LUD with non-target A865/A866/A867 restored to E/E/K.
- `prepared/egfr_wt_6lud_backmutant.pdb`: same 6LUD frame with M790T, S797C,
  R858L, and A865/A866/A867 restored.

The current receptors were prepared with Meeko and Gasteiger charges:

```bash
/home/zhangxs/anaconda3/envs/genmol/bin/mk_prepare_receptor.py \
  --read_pdb prepared/egfr_mut_6lud_triple_clean.pdb \
  -o egfr_mut_6lud_meeko --write_pdbqt --charge_model gasteiger -a

/home/zhangxs/anaconda3/envs/genmol/bin/mk_prepare_receptor.py \
  --read_pdb prepared/egfr_wt_6lud_backmutant.pdb \
  -o egfr_wt_6lud_meeko --write_pdbqt --charge_model gasteiger -a
```

Example control-cache command:

```bash
/home/zhangxs/anaconda3/envs/genmol/bin/python scripts/exps/egfr_lead/docking.py \
  --include_controls \
  --output_csv scripts/exps/egfr_lead/results/egfr_docking_cache.csv \
  --mut_receptor scripts/exps/egfr_lead/docking/egfr_mut.pdbqt \
  --wt_receptor scripts/exps/egfr_lead/docking/egfr_wt.pdbqt \
  --mut_box_center=-49.731,-0.039,-18.220 \
  --wt_box_center=-49.731,-0.039,-18.220
```

The output cache format is:

```csv
smiles,d_mut,d_wt
```

`d_mut` and `d_wt` are raw docking affinities in kcal/mol. More negative is
better. The EGFR oracle converts them into `d_aff` and `d_sel`.

Sanity-check status:

- 6LUD YY3 redocking into the Meeko mutant receptor gives top score `-8.4`
  and direct heavy-atom RMSD about `0.686 A`, passing the common `<2 A`
  redocking sanity threshold.
- ATP-pocket controls with qvina exhaustiveness 8:

```text
osimertinib  d_mut=-7.8  d_wt=-7.7  delta=+0.1
erlotinib    d_mut=-6.6  d_wt=-6.7  delta=-0.1
gefitinib    d_mut=-7.4  d_wt=-8.1  delta=-0.7
afatinib     d_mut=-7.3  d_wt=-8.1  delta=-0.8
```

This is an improvement over the earlier 6LUD-vs-1M17 comparison: osimertinib is
no longer incorrectly WT-favored. The WT-like controls are WT-favored, as
expected. The signal is still modest/noisy, so top candidates should be
rescored with GNINA or MM-GBSA before drawing final chemical conclusions.
