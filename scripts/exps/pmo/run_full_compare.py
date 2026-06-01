import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


ORACLES = [
    "albuterol_similarity",
    "amlodipine_mpo",
    "celecoxib_rediscovery",
    "deco_hop",
    "drd2",
    "fexofenadine_mpo",
    "gsk3b",
    "isomers_c7h8n2o2",
    "isomers_c9h10n2o2pf2cl",
    "jnk3",
    "median1",
    "median2",
    "mestranol_similarity",
    "osimertinib_mpo",
    "perindopril_mpo",
    "qed",
    "ranolazine_mpo",
    "scaffold_hop",
    "sitagliptin_mpo",
    "thiothixene_rediscovery",
    "troglitazone_rediscovery",
    "valsartan_smarts",
    "zaleplon_mpo",
]
SEEDS = [0, 1, 2]


def result_path(oracle, seed, method, scorer, temp):
    base = f"{oracle}_{seed}"
    if method == "random":
        return Path("scripts/exps/pmo/main/genmol/results") / f"{base}.csv"
    temp_name = str(temp).replace(".", "p")
    return Path("scripts/exps/pmo/main/genmol/results") / (
        f"{base}_attribution_{scorer}_t{temp_name}.csv"
    )


def is_complete(path, expected_rows):
    if not path.exists():
        return False
    with path.open() as f:
        return sum(1 for _ in f) >= expected_rows


def build_command(oracle, seed, method, max_oracle_calls, scorer, temp):
    command = [
        sys.executable,
        "-u",
        "scripts/exps/pmo/run.py",
        "-o",
        oracle,
        "-s",
        str(seed),
        "--max_oracle_calls",
        str(max_oracle_calls),
    ]
    if method == "attribution":
        command.extend([
            "--remask_strategy",
            "attribution",
            "--attribution_scorer",
            scorer,
            "--attribution_temp",
            str(temp),
        ])
    else:
        command.extend(["--remask_strategy", "random"])
    return command


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="2,3,4")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--max_oracle_calls", type=int, default=10000)
    parser.add_argument("--attribution_scorer", default="oracle", choices=["oracle", "qed"])
    parser.add_argument("--attribution_temp", type=float, default=0.5)
    parser.add_argument("--no_skip", action="store_true")
    args = parser.parse_args()

    gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    seeds = [int(seed.strip()) for seed in args.seeds.split(",") if seed.strip()]
    results_dir = Path("scripts/exps/pmo/main/genmol/results")
    log_dir = Path("scripts/exps/pmo/logs/full_compare")
    results_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for oracle in ORACLES:
        for seed in seeds:
            for method in ["random", "attribution"]:
                out = result_path(
                    oracle,
                    seed,
                    method,
                    args.attribution_scorer,
                    args.attribution_temp,
                )
                if not args.no_skip and is_complete(out, args.max_oracle_calls):
                    print(f"[skip] {out}", flush=True)
                    continue
                jobs.append((oracle, seed, method))

    print(f"[plan] queued_jobs={len(jobs)} gpus={','.join(gpus)}", flush=True)
    running = []
    completed = 0
    failed = 0

    while jobs or running:
        still_running = []
        for job in running:
            rc = job["proc"].poll()
            if rc is None:
                still_running.append(job)
                continue
            job["log_file"].close()
            elapsed = time.time() - job["started"]
            status = "done" if rc == 0 else "failed"
            if rc == 0:
                completed += 1
            else:
                failed += 1
            print(
                f"[{status}] rc={rc} elapsed={elapsed:.1f}s method={job['method']} "
                f"oracle={job['oracle']} seed={job['seed']} log={job['log_path']}",
                flush=True,
            )
        running = still_running

        used_gpus = {job["gpu"] for job in running}
        free_gpus = [gpu for gpu in gpus if gpu not in used_gpus]
        while jobs and free_gpus:
            gpu = free_gpus.pop(0)
            oracle, seed, method = jobs.pop(0)
            log_path = log_dir / f"{method}_{oracle}_seed{seed}.log"
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            env["MPLCONFIGDIR"] = "/tmp/matplotlib-genmol"
            command = build_command(
                oracle,
                seed,
                method,
                args.max_oracle_calls,
                args.attribution_scorer,
                args.attribution_temp,
            )
            log_file = log_path.open("w")
            print(
                f"[start] gpu={gpu} method={method} oracle={oracle} "
                f"seed={seed} log={log_path}",
                flush=True,
            )
            proc = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT, env=env)
            running.append({
                "proc": proc,
                "log_file": log_file,
                "gpu": gpu,
                "method": method,
                "oracle": oracle,
                "seed": seed,
                "log_path": log_path,
                "started": time.time(),
            })

        if running:
            time.sleep(10)

    print(f"[summary] completed={completed} failed={failed}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
