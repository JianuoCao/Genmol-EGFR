import argparse
import csv
import os
import re
import subprocess
from pathlib import Path
from typing import Optional


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GNINA = ROOT / "tools" / "gnina" / "gnina"
DEFAULT_OBABEL = Path("/home/zhangxs/anaconda3/envs/genmol/bin/obabel")
DEFAULT_NVIDIA_LIB_ROOT = Path(
    "/home/zhangxs/anaconda3/envs/genmol/lib/python3.10/site-packages/nvidia"
)
DEFAULT_MUT_RECEPTOR = (
    ROOT / "scripts/exps/egfr_lead/docking/prepared/egfr_mut_6lud_triple_clean.pdb"
)
DEFAULT_WT_RECEPTOR = (
    ROOT / "scripts/exps/egfr_lead/docking/prepared/egfr_wt_6lud_backmutant.pdb"
)


def nvidia_library_path(root: Path) -> str:
    if not root.exists():
        return ""
    return ":".join(str(path) for path in root.rglob("lib") if path.is_dir())


def gnina_env(args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    lib_path = nvidia_library_path(args.nvidia_lib_root)
    if lib_path:
        current = env.get("LD_LIBRARY_PATH")
        env["LD_LIBRARY_PATH"] = f"{lib_path}:{current}" if current else lib_path
    return env


def safe_name(index: int, receptor_name: str) -> str:
    return f"mol_{index:03d}_{receptor_name}"


def parse_gnina_table(stdout: str) -> list[dict[str, float]]:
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
        rows.append(
            {
                "mode": float(match.group(1)),
                "affinity": float(match.group(2)),
                "intramol": float(match.group(3)),
                "cnn_pose": float(match.group(4)),
                "cnn_affinity": float(match.group(5)),
            }
        )
    return rows


def best_pose(rows: list[dict[str, float]], by: str) -> Optional[dict[str, float]]:
    if not rows:
        return None
    if by == "affinity":
        return min(rows, key=lambda row: row["affinity"])
    if by == "cnn_pose":
        return max(rows, key=lambda row: row["cnn_pose"])
    if by == "cnn_affinity":
        return max(rows, key=lambda row: row["cnn_affinity"])
    raise ValueError(f"unknown best-by mode: {by}")


def run_command(cmd: list[str], env: dict[str, str], timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)


def generate_ligand(smiles: str, ligand_sdf: Path, args: argparse.Namespace) -> None:
    cmd = [str(args.obabel), f"-:{smiles}", "--gen3D", "-O", str(ligand_sdf)]
    result = run_command(cmd, os.environ.copy(), args.gen3d_timeout)
    if result.returncode != 0:
        raise RuntimeError(f"obabel failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}")


def run_gnina(
    ligand_sdf: Path,
    receptor: Path,
    output_sdf: Path,
    log_path: Path,
    args: argparse.Namespace,
) -> list[dict[str, float]]:
    cmd = [
        str(args.gnina),
        "-r",
        str(receptor),
        "-l",
        str(ligand_sdf),
        "--center_x",
        str(args.center_x),
        "--center_y",
        str(args.center_y),
        "--center_z",
        str(args.center_z),
        "--size_x",
        str(args.size_x),
        "--size_y",
        str(args.size_y),
        "--size_z",
        str(args.size_z),
        "--cnn_scoring",
        args.cnn_scoring,
        "--num_modes",
        str(args.num_modes),
        "--exhaustiveness",
        str(args.exhaustiveness),
        "--seed",
        str(args.seed),
        "-o",
        str(output_sdf),
    ]
    result = run_command(cmd, gnina_env(args), args.gnina_timeout)
    log_path.write_text(
        "Commandline: " + " ".join(cmd) + "\n\nSTDOUT:\n" + result.stdout + "\nSTDERR:\n" + result.stderr
    )
    if result.returncode != 0:
        raise RuntimeError(f"gnina failed with return code {result.returncode}; see {log_path}")
    return parse_gnina_table(result.stdout + "\n" + result.stderr)


def read_existing(path: Path) -> set[int]:
    if not path.exists():
        return set()
    with path.open(newline="") as f:
        return {int(row["idx"]) for row in csv.DictReader(f) if row.get("status") == "ok"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--smiles_col", default="smiles")
    parser.add_argument("--work_dir", default=None)
    parser.add_argument("--gnina", type=Path, default=DEFAULT_GNINA)
    parser.add_argument("--obabel", type=Path, default=DEFAULT_OBABEL)
    parser.add_argument("--nvidia_lib_root", type=Path, default=DEFAULT_NVIDIA_LIB_ROOT)
    parser.add_argument("--mut_receptor", type=Path, default=DEFAULT_MUT_RECEPTOR)
    parser.add_argument("--wt_receptor", type=Path, default=DEFAULT_WT_RECEPTOR)
    parser.add_argument("--center_x", type=float, default=-49.731)
    parser.add_argument("--center_y", type=float, default=-0.039)
    parser.add_argument("--center_z", type=float, default=-18.220)
    parser.add_argument("--size_x", type=float, default=22.5)
    parser.add_argument("--size_y", type=float, default=22.5)
    parser.add_argument("--size_z", type=float, default=22.5)
    parser.add_argument("--cnn_scoring", default="rescore")
    parser.add_argument("--num_modes", type=int, default=9)
    parser.add_argument("--exhaustiveness", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--best_by", choices=["affinity", "cnn_pose", "cnn_affinity"], default="cnn_pose")
    parser.add_argument("--start", type=int, default=1, help="1-based starting row index")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--gen3d_timeout", type=int, default=120)
    parser.add_argument("--gnina_timeout", type=int, default=600)
    args = parser.parse_args()

    input_csv = Path(args.input_csv)
    output_csv = Path(args.output_csv)
    work_dir = Path(args.work_dir) if args.work_dir else output_csv.with_suffix("")
    lig_dir = work_dir / "ligands"
    pose_dir = work_dir / "poses"
    log_dir = work_dir / "logs"
    for path in (lig_dir, pose_dir, log_dir, output_csv.parent):
        path.mkdir(parents=True, exist_ok=True)

    with input_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
        input_fields = list(rows[0].keys()) if rows else []
    if not rows:
        raise ValueError(f"no rows in {input_csv}")
    if args.smiles_col not in input_fields:
        raise ValueError(f"{input_csv} must contain {args.smiles_col!r}")

    selected = list(enumerate(rows, start=1))
    selected = [(idx, row) for idx, row in selected if idx >= args.start]
    if args.limit is not None:
        selected = selected[: args.limit]

    existing = set() if args.overwrite else read_existing(output_csv)
    output_fields = [
        "idx",
        *input_fields,
        "mut_gnina_affinity",
        "mut_gnina_intramol",
        "mut_gnina_cnn_pose",
        "mut_gnina_cnn_affinity",
        "mut_gnina_best_mode",
        "wt_gnina_affinity",
        "wt_gnina_intramol",
        "wt_gnina_cnn_pose",
        "wt_gnina_cnn_affinity",
        "wt_gnina_best_mode",
        "delta_gnina_affinity",
        "delta_gnina_cnn_affinity",
        "mut_pose_sdf",
        "wt_pose_sdf",
        "mut_log",
        "wt_log",
        "status",
        "error",
    ]
    needs_header = args.overwrite or not output_csv.exists() or output_csv.stat().st_size == 0
    mode = "w" if args.overwrite else "a"
    with output_csv.open(mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=output_fields)
        if needs_header:
            writer.writeheader()

        for idx, row in selected:
            if idx in existing:
                print(f"skip existing idx={idx}")
                continue
            out_row = {"idx": idx, **row}
            try:
                ligand_sdf = lig_dir / f"mol_{idx:03d}.sdf"
                if args.overwrite or not ligand_sdf.exists():
                    generate_ligand(row[args.smiles_col], ligand_sdf, args)

                receptor_specs = {
                    "mut": args.mut_receptor,
                    "wt": args.wt_receptor,
                }
                for receptor_name, receptor in receptor_specs.items():
                    name = safe_name(idx, receptor_name)
                    pose_sdf = pose_dir / f"{name}.sdf"
                    log_path = log_dir / f"{name}.log"
                    gnina_rows = run_gnina(ligand_sdf, receptor, pose_sdf, log_path, args)
                    best = best_pose(gnina_rows, args.best_by)
                    if best is None:
                        raise RuntimeError(f"gnina produced no score rows for {name}; see {log_path}")
                    out_row[f"{receptor_name}_gnina_affinity"] = best["affinity"]
                    out_row[f"{receptor_name}_gnina_intramol"] = best["intramol"]
                    out_row[f"{receptor_name}_gnina_cnn_pose"] = best["cnn_pose"]
                    out_row[f"{receptor_name}_gnina_cnn_affinity"] = best["cnn_affinity"]
                    out_row[f"{receptor_name}_gnina_best_mode"] = int(best["mode"])
                    out_row[f"{receptor_name}_pose_sdf"] = str(pose_sdf)
                    out_row[f"{receptor_name}_log"] = str(log_path)

                out_row["delta_gnina_affinity"] = (
                    float(out_row["wt_gnina_affinity"]) - float(out_row["mut_gnina_affinity"])
                )
                out_row["delta_gnina_cnn_affinity"] = (
                    float(out_row["mut_gnina_cnn_affinity"]) - float(out_row["wt_gnina_cnn_affinity"])
                )
                out_row["status"] = "ok"
                out_row["error"] = ""
                print(
                    f"idx={idx} ok "
                    f"mut_aff={out_row['mut_gnina_affinity']:.3f} "
                    f"wt_aff={out_row['wt_gnina_affinity']:.3f} "
                    f"delta_aff={out_row['delta_gnina_affinity']:.3f} "
                    f"delta_cnn={out_row['delta_gnina_cnn_affinity']:.3f}",
                    flush=True,
                )
            except Exception as exc:
                out_row["status"] = "failed"
                out_row["error"] = str(exc)
                print(f"idx={idx} failed: {exc}", flush=True)
            writer.writerow(out_row)
            f.flush()


if __name__ == "__main__":
    main()
