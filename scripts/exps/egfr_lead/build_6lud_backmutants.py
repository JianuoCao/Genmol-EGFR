import argparse
import os
from dataclasses import dataclass

import numpy as np


BACKBONE = {"N", "CA", "C", "O", "OXT"}


@dataclass
class Atom:
    line: str
    record: str
    serial: int
    name: str
    altloc: str
    resname: str
    chain: str
    resseq: int
    icode: str
    xyz: np.ndarray
    occupancy: str
    bfactor: str
    element: str
    charge: str


def parse_atom(line: str) -> Atom:
    return Atom(
        line=line.rstrip("\n"),
        record=line[0:6],
        serial=int(line[6:11]),
        name=line[12:16],
        altloc=line[16:17],
        resname=line[17:20],
        chain=line[21:22],
        resseq=int(line[22:26]),
        icode=line[26:27],
        xyz=np.array(
            [float(line[30:38]), float(line[38:46]), float(line[46:54])],
            dtype=float,
        ),
        occupancy=line[54:60],
        bfactor=line[60:66],
        element=line[76:78] if len(line) >= 78 else "  ",
        charge=line[78:80] if len(line) >= 80 else "  ",
    )


def format_atom(atom: Atom, serial: int, resname: str | None = None, xyz=None) -> str:
    xyz = atom.xyz if xyz is None else xyz
    resname = atom.resname if resname is None else resname
    return (
        f"{atom.record}{serial:5d} {atom.name}{atom.altloc}{resname:>3s} "
        f"{atom.chain}{atom.resseq:4d}{atom.icode}   "
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
        f"{atom.occupancy}{atom.bfactor}          {atom.element:>2s}{atom.charge:>2s}"
    )


def read_atoms(path: str) -> list[Atom]:
    atoms = []
    with open(path) as f:
        for line in f:
            if line.startswith("ATOM"):
                atom = parse_atom(line)
                if atom.altloc not in (" ", "A"):
                    continue
                atoms.append(atom)
    return atoms


def residues(atoms: list[Atom]) -> dict[tuple[str, int, str], list[Atom]]:
    out = {}
    for atom in atoms:
        out.setdefault((atom.chain, atom.resseq, atom.icode), []).append(atom)
    return out


def atom_by_name(residue_atoms: list[Atom], name: str) -> Atom:
    for atom in residue_atoms:
        if atom.name.strip() == name:
            return atom
    raise KeyError(name)


def kabsch_transform(src: np.ndarray, dst: np.ndarray):
    src_centroid = src.mean(axis=0)
    dst_centroid = dst.mean(axis=0)
    src_centered = src - src_centroid
    dst_centered = dst - dst_centroid
    cov = src_centered.T @ dst_centered
    v, _, wt = np.linalg.svd(cov)
    det = np.linalg.det(v @ wt)
    correction = np.eye(3)
    correction[-1, -1] = det
    rot = v @ correction @ wt

    def transform(xyz):
        return (xyz - src_centroid) @ rot + dst_centroid

    return transform


def local_transform(donor_atoms: list[Atom], target_atoms: list[Atom]):
    names = ["N", "CA", "C"]
    src = np.stack([atom_by_name(donor_atoms, name).xyz for name in names])
    dst = np.stack([atom_by_name(target_atoms, name).xyz for name in names])
    return kabsch_transform(src, dst)


def make_model(
    template_atoms: list[Atom],
    donor_residues: dict[tuple[str, int, str], list[Atom]],
    mutations: dict[int, tuple[str, int]],
) -> list[str]:
    template_residues = residues(template_atoms)
    sidechains = {}
    resnames = {}

    for target_resseq, (target_resname, donor_resseq) in mutations.items():
        key = ("A", target_resseq, " ")
        donor_key = ("A", donor_resseq, " ")
        target_atoms = template_residues[key]
        donor_atoms = donor_residues[donor_key]
        transform = local_transform(donor_atoms, target_atoms)
        sidechains[target_resseq] = [
            (atom, transform(atom.xyz))
            for atom in donor_atoms
            if atom.name.strip() not in BACKBONE
        ]
        resnames[target_resseq] = target_resname

    output = []
    serial = 1
    seen_residues = []
    for atom in template_atoms:
        key = (atom.chain, atom.resseq, atom.icode)
        if not seen_residues or seen_residues[-1] != key:
            seen_residues.append(key)

    for key in seen_residues:
        residue_atoms = template_residues[key]
        resseq = key[1]
        if resseq not in mutations:
            for atom in residue_atoms:
                output.append(format_atom(atom, serial))
                serial += 1
            continue

        resname = resnames[resseq]
        for atom in residue_atoms:
            if atom.name.strip() in BACKBONE:
                output.append(format_atom(atom, serial, resname=resname))
                serial += 1
        for donor_atom, xyz in sidechains[resseq]:
            template_atom = residue_atoms[0]
            graft = Atom(
                line=donor_atom.line,
                record=donor_atom.record,
                serial=donor_atom.serial,
                name=donor_atom.name,
                altloc=" ",
                resname=resname,
                chain=template_atom.chain,
                resseq=resseq,
                icode=template_atom.icode,
                xyz=xyz,
                occupancy=template_atom.occupancy,
                bfactor=template_atom.bfactor,
                element=donor_atom.element,
                charge=donor_atom.charge,
            )
            output.append(format_atom(graft, serial, resname=resname))
            serial += 1
    output.append("TER")
    output.append("END")
    return output


def write_model(path: str, lines: list[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for line in lines:
            f.write(line + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", default="scripts/exps/egfr_lead/docking/raw/6LUD.pdb")
    parser.add_argument("--donor", default="scripts/exps/egfr_lead/docking/raw/1M17.pdb")
    parser.add_argument("--out_dir", default="scripts/exps/egfr_lead/docking/prepared")
    args = parser.parse_args()

    template_atoms = read_atoms(args.template)
    donor_residues = residues(read_atoms(args.donor))

    restore_non_target = {
        865: ("GLU", 841),
        866: ("GLU", 842),
        867: ("LYS", 843),
    }
    restore_all = {
        790: ("THR", 766),
        797: ("CYS", 773),
        858: ("LEU", 834),
        **restore_non_target,
    }

    write_model(
        os.path.join(args.out_dir, "egfr_mut_6lud_triple_clean.pdb"),
        make_model(template_atoms, donor_residues, restore_non_target),
    )
    write_model(
        os.path.join(args.out_dir, "egfr_wt_6lud_backmutant.pdb"),
        make_model(template_atoms, donor_residues, restore_all),
    )
    print("wrote 6LUD-derived mutant and WT-like backmutant receptors")


if __name__ == "__main__":
    main()
