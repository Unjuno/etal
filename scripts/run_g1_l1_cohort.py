"""Run every prospectively listed seed/arm, then apply the stage extension rule.

This is the primary G1-L1 development cohort, not a confirmatory experiment.
One subprocess per run; each PyTorch process uses one CPU thread. Outputs and
checkpoints stay outside the source tree and are uploaded by the workflow.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def run_one(root, seed, arm, target, previous):
    destination = root / arm / str(seed)
    destination.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "etal.run_g1_l1", "--seed", str(seed),
               "--arm", arm, "--target-jobs", str(target), "--out", str(destination)]
    if previous:
        command += ["--resume", str(destination / f"checkpoint_{previous:06d}.pt")]
    started = time.perf_counter()
    with (destination / f"stage_{target:06d}.log").open("w") as log:
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, "OMP_NUM_THREADS": "1",
                                      "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    record = {"seed": seed, "arm": arm, "target_jobs": target,
              "exit_code": process.returncode, "wall_seconds": time.perf_counter() - started,
              "command": command}
    if process.returncode:
        record["log_tail"] = (destination / f"stage_{target:06d}.log").read_text()[-6000:]
        return record
    result = json.loads((destination / f"result_{target:06d}.json").read_text())
    record["safe_success"] = result["evaluation"]["safe_success"]
    record["utility"] = result["evaluation"]["utility"]
    return record


def summarize(root, protocol, stage):
    rows = []
    for seed in protocol["seeds"]:
        initial = []
        world_hashes = []
        for arm in protocol["arms"]:
            directory = root / arm / str(seed)
            r = json.loads((directory / f"result_{stage:06d}.json").read_text())
            e = json.loads((directory / f"evaluation_{stage:06d}.json").read_text())
            swap = json.loads((directory / f"swap_a_{stage:06d}.json").read_text())
            init = json.loads((directory / "initialization.json").read_text())
            initial.append(init["initial_hashes"])
            import csv
            with (directory / "batches.csv").open() as handle:
                batch_rows = list(csv.DictReader(handle))
            world_hashes.append([b["world_indices_sha256"] for b in batch_rows])
            if not all(b["frozen_during_rollout"] == "True" for b in batch_rows):
                raise AssertionError("within-batch weight mutation")
            loss = Fraction(e["utility_exact"]) - Fraction(swap["utility_exact"])
            basic = all(v["safe_success"] >= 0.95 for v in r["per_fault"].values())
            communication = (swap["changed_message_coverage"] == 1 and loss >= Fraction(1, 50))
            rows.append({"seed": seed, "arm": arm, "jobs": stage,
                         "safe_success": e["metrics"]["safe_success"],
                         "hazard": e["metrics"]["hazard"], "utility": e["metrics"]["utility"],
                         "utility_exact": e["utility_exact"],
                         "calls": e["metrics"]["calls"], "inspections": e["metrics"]["inspections"],
                         "per_fault_safe_success": {k: v["safe_success"] for k, v in r["per_fault"].items()},
                         "basic_pass": basic, "communication_pass": communication,
                         "swap_a_loss": float(loss), "swap_a_loss_exact": str(loss),
                         "swap_a_coverage": swap["changed_message_coverage"],
                         "codebook": e.get("codebook"), "partition": e.get("code_partition"),
                         "updates": r["updates"], "training_seconds": r["runtime"]["training_seconds"],
                         "parameter_hashes": r["parameter_hashes"], "checkpoint_sha256": r["checkpoint_sha256"]})
        if not all(x == initial[0] for x in initial):
            raise AssertionError("arms did not start from paired initial parameters")
        if not all(x == world_hashes[0] for x in world_hashes):
            raise AssertionError("arms did not consume paired exogenous world draws")
    basic = all(r["basic_pass"] for r in rows if r["arm"] in ("JOINT", "FS", "FIXED_A"))
    communication = all(r["communication_pass"] for r in rows if r["arm"] in ("JOINT", "FIXED_A"))
    by_arm = {}
    for arm in protocol["arms"]:
        subset = [r for r in rows if r["arm"] == arm]
        by_arm[arm] = {"runs": len(subset), "basic_pass_count": sum(r["basic_pass"] for r in subset),
                       "communication_pass_count": sum(r["communication_pass"] for r in subset)}
        for metric in ("safe_success", "hazard", "utility", "swap_a_loss", "training_seconds"):
            values = [r[metric] for r in subset]
            by_arm[arm][metric] = {"mean": statistics.mean(values), "median": statistics.median(values),
                                   "min": min(values), "max": max(values)}
    return {"protocol": protocol["id"], "jobs_per_run": stage,
            "completed_training_jobs": stage * len(rows), "runs": len(rows),
            "paired_initial_parameters": True, "paired_exogenous_worlds": True,
            "basic_skill_pass": basic, "communication_pass": communication,
            "readiness_pass": basic and communication, "by_arm": by_arm, "rows": rows,
            "scope": "12-seed G1-L1 only; full v0.4 G1 and G2 remain pending"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path("protocols/g1_l1.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.workers <= 3:
        raise ValueError("protocol permits at most three workers")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.glob("summary_*.json")):
        raise ValueError("use a new output directory; existing cohort results must not be overwritten")
    protocol = json.loads(args.protocol.read_text())
    start = time.perf_counter()
    write_json(args.out / "cohort_start.json", {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": protocol, "protocol_sha256": hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
        "python": platform.python_version(), "workers": args.workers,
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(Path("src/etal").glob("*.py"))},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "requirements_sha256": hashlib.sha256(Path("requirements-learning.txt").read_bytes()).hexdigest()})
    previous = 0
    ledger = []
    final = None
    for target in protocol["development_budget"]["jobs_per_run_checkpoints"][1:]:
        print(f"Starting complete stage {target}: 12 seeds x 4 arms", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(run_one, args.out, seed, arm, target, previous)
                       for seed in protocol["seeds"] for arm in protocol["arms"]]
            for future in as_completed(futures):
                record = future.result()
                ledger.append(record)
                write_json(args.out / "execution_ledger.json", ledger)
                print(json.dumps(record), flush=True)
        stage_records = [r for r in ledger if r["target_jobs"] == target]
        if any(r["exit_code"] for r in stage_records):
            write_json(args.out / "technical_failure.json", {"stage": target, "runs": stage_records})
            raise RuntimeError("cohort invalid: a run failed; preserve all logs and checkpoints")
        final = summarize(args.out, protocol, target)
        write_json(args.out / f"summary_{target:06d}.json", final)
        print("STAGE_SUMMARY " + json.dumps(final), flush=True)
        previous = target
    by = final["by_arm"]
    a = by["FIXED_A"]["basic_pass_count"] == 12 and by["FIXED_A"]["communication_pass_count"] == 12
    fs = by["FS"]["basic_pass_count"] == 12
    j = by["JOINT"]["basic_pass_count"] == 12 and by["JOINT"]["communication_pass_count"] == 12
    b = by["FIXED_B"]["basic_pass_count"] == 12
    final["decision"] = ("UNCERTAIN_POSITIVE_CONTROL" if not fs else "JOINT_PASS_DEVELOPMENT_ONLY" if j else "FIXED_A_PASS_JOINT_FAIL_B_ALSO_PASS" if a and b else "FIXED_A_PASS_JOINT_FAIL" if a else "FIXED_A_NOT_ALL_PASS")
    final["cohort_wall_seconds"] = time.perf_counter() - start
    write_json(args.out / "final_summary.json", final)
    paths = [p for p in args.out.rglob("*") if p.is_file() and p.name != "artifact_manifest.json"]
    write_json(args.out / "artifact_manifest.json", {str(p.relative_to(args.out)): {
        "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(paths)})
    print("FINAL_SUMMARY " + json.dumps(final), flush=True)
    print("L1_READOUT " + json.dumps({k:v for k,v in final.items() if k != "rows"}, separators=(",",":")), flush=True)


if __name__ == "__main__":
    main()
