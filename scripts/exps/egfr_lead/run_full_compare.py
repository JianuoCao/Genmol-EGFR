import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def result_path(start_id, threshold, seed, method):
    base = f"egfr_seed_id{start_id}_thr{threshold}_{seed}"
    suffix = "" if method == "random" else "_attribution_population_t0p5"
    return Path("scripts/exps/egfr_lead/results") / f"{base}{suffix}.csv"


def is_complete(path, expected_rows):
    if not path.exists():
        return False
    with path.open() as f:
        return max(sum(1 for _ in f) - 1, 0) >= expected_rows


def build_command(start_id, threshold, seed, method, args):
    command = [
        sys.executable,
        "-u",
        "scripts/exps/egfr_lead/run.py",
        "-i",
        str(start_id),
        "-d",
        str(threshold),
        "-s",
        str(seed),
        "-m",
        args.model_path,
        "--num_gen",
        str(args.num_gen),
        "--num_iter",
        str(args.num_iter),
        "--max_oracle_calls",
        str(args.max_oracle_calls),
        "--seed_mode",
        args.seed_mode,
        "--output_csv",
        str(result_path(start_id, threshold, seed, method)),
    ]
    if method == "attribution":
        command.extend([
            "--remask_strategy",
            "attribution",
            "--attribution_scorer",
            "population",
            "--attribution_temp",
            "0.5",
        ])
    else:
        command.extend(["--remask_strategy", "random"])
    if args.use_docking:
        command.append("--use_docking")
    if args.real_docking:
        command.extend([
            "--real_docking",
            f"--mut_box_center={args.box_center}",
            f"--wt_box_center={args.box_center}",
        ])
    return command


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--seed_ids", default="0,1,2,3")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--thresholds", default="0.25")
    parser.add_argument("--methods", default="random")
    parser.add_argument("--model_path", default="../genmol-0/ckpts/model.ckpt")
    parser.add_argument("--num_gen", type=int, default=32)
    parser.add_argument("--num_iter", type=int, default=10)
    parser.add_argument("--max_oracle_calls", type=int, default=200)
    parser.add_argument("--seed_mode", choices=["selected", "all_controls"], default="selected")
    parser.add_argument("--use_docking", action="store_true")
    parser.add_argument("--real_docking", action="store_true")
    parser.add_argument("--box_center", default="-49.731,-0.039,-18.220")
    parser.add_argument("--no_skip", action="store_true")
    args = parser.parse_args()

    gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    seed_ids = [int(x) for x in args.seed_ids.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    thresholds = [x.strip() for x in args.thresholds.split(",") if x.strip()]
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    expected_rows = args.max_oracle_calls

    log_dir = Path("scripts/exps/egfr_lead/logs/full_compare")
    result_dir = Path("scripts/exps/egfr_lead/results")
    log_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for threshold in thresholds:
        for start_id in seed_ids:
            for seed in seeds:
                for method in methods:
                    out = result_path(start_id, threshold, seed, method)
                    if not args.no_skip and is_complete(out, expected_rows):
                        print(f"[skip] {out}", flush=True)
                        continue
                    jobs.append((start_id, threshold, seed, method))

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
            completed += int(rc == 0)
            failed += int(rc != 0)
            print(
                f"[{status}] rc={rc} elapsed={elapsed:.1f}s method={job['method']} "
                f"idx={job['start_id']} thr={job['threshold']} seed={job['seed']} "
                f"log={job['log_path']}",
                flush=True,
            )
        running = still_running

        used_gpus = {job["gpu"] for job in running}
        free_gpus = [gpu for gpu in gpus if gpu not in used_gpus]
        while jobs and free_gpus:
            gpu = free_gpus.pop(0)
            start_id, threshold, seed, method = jobs.pop(0)
            log_path = log_dir / f"{method}_id{start_id}_thr{threshold}_seed{seed}.log"
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            env["MPLCONFIGDIR"] = "/tmp/matplotlib-egfr-lead"
            command = build_command(start_id, threshold, seed, method, args)
            log_file = log_path.open("w")
            print(
                f"[start] gpu={gpu} method={method} idx={start_id} "
                f"thr={threshold} seed={seed} log={log_path}",
                flush=True,
            )
            proc = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT, env=env)
            running.append({
                "proc": proc,
                "log_file": log_file,
                "gpu": gpu,
                "method": method,
                "start_id": start_id,
                "threshold": threshold,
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
