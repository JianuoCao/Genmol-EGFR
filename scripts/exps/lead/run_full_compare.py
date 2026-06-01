import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


TARGETS = ["parp1", "fa7", "5ht1b", "braf", "jak2"]
START_IDS = [0, 1, 2]
SEEDS = [0, 1, 2]


def result_path(target, start_id, threshold, seed, method):
    base = f"{target}_id{start_id}_thr{threshold}_{seed}"
    if method == "random":
        return Path("scripts/exps/lead/results") / f"{base}.csv"
    return Path("scripts/exps/lead/results") / f"{base}_attribution_population_t0p5.csv"


def is_complete(path, expected_rows):
    if not path.exists():
        return False
    with path.open() as f:
        return sum(1 for _ in f) >= expected_rows


def build_command(target, start_id, threshold, seed, method, model_path, num_gen, num_iter):
    command = [
        sys.executable,
        "-u",
        "scripts/exps/lead/run.py",
        "-o",
        target,
        "-i",
        str(start_id),
        "-d",
        str(threshold),
        "-s",
        str(seed),
        "-m",
        model_path,
        "--num_gen",
        str(num_gen),
        "--num_iter",
        str(num_iter),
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
    return command


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="2,3,4")
    parser.add_argument("--thresholds", default="0.4")
    parser.add_argument("--model_path", default="../genmol-0/ckpts/model.ckpt")
    parser.add_argument("--num_gen", type=int, default=100)
    parser.add_argument("--num_iter", type=int, default=10)
    parser.add_argument("--no_skip", action="store_true")
    args = parser.parse_args()

    gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    thresholds = [threshold.strip() for threshold in args.thresholds.split(",") if threshold.strip()]
    expected_rows = args.num_gen * args.num_iter
    log_dir = Path("scripts/exps/lead/logs/full_compare")
    log_dir.mkdir(parents=True, exist_ok=True)
    Path("scripts/exps/lead/results").mkdir(parents=True, exist_ok=True)

    jobs = []
    for threshold in thresholds:
        for target in TARGETS:
            for start_id in START_IDS:
                for seed in SEEDS:
                    for method in ["random", "attribution"]:
                        out = result_path(target, start_id, threshold, seed, method)
                        if not args.no_skip and is_complete(out, expected_rows):
                            print(f"[skip] {out}", flush=True)
                            continue
                        jobs.append((target, start_id, threshold, seed, method))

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
                f"target={job['target']} idx={job['start_id']} "
                f"thr={job['threshold']} seed={job['seed']} log={job['log_path']}",
                flush=True)
        running = still_running

        used_gpus = {job["gpu"] for job in running}
        free_gpus = [gpu for gpu in gpus if gpu not in used_gpus]
        while jobs and free_gpus:
            gpu = free_gpus.pop(0)
            target, start_id, threshold, seed, method = jobs.pop(0)
            log_path = log_dir / f"{method}_{target}_id{start_id}_thr{threshold}_seed{seed}.log"
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            env["MPLCONFIGDIR"] = "/tmp/matplotlib-genmol"
            command = build_command(
                target, start_id, threshold, seed, method,
                args.model_path, args.num_gen, args.num_iter)
            log_file = log_path.open("w")
            print(
                f"[start] gpu={gpu} method={method} target={target} "
                f"idx={start_id} thr={threshold} seed={seed} log={log_path}",
                flush=True)
            proc = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT, env=env)
            running.append({
                "proc": proc,
                "log_file": log_file,
                "gpu": gpu,
                "method": method,
                "target": target,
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
