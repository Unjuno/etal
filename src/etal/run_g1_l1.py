"""Run one prospective G1-L1 seed/arm stage and preserve the full learning log."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

from .learning_l1 import ARMS, TrainingSession, module_hashes


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--target-jobs", type=int, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    session = TrainingSession.load(args.resume) if args.resume else TrainingSession(args.seed, args.arm)
    if session.seed != args.seed or session.arm != args.arm:
        raise ValueError("seed/arm do not match the resume checkpoint")
    if args.target_jobs < session.jobs:
        raise ValueError("cannot decrease completed jobs")
    beginning_jobs = session.jobs
    if not args.resume:
        zero = session.evaluate()
        write_json(args.out / "evaluation_000000.json", zero)
        session.save(args.out / "checkpoint_000000.pt")
        write_json(args.out / "initialization.json", {
            "seed": args.seed, "arm": args.arm, "config": asdict(session.config),
            "initial_hashes": session.initial_hashes, "runtime": session.runtime()})

    def progress(batch, evaluation):
        print(json.dumps({"seed": args.seed, "arm": args.arm,
                          "jobs": session.jobs, "updates": session.updates,
                          "greedy_safe_success": evaluation["metrics"]["safe_success"],
                          "greedy_utility": evaluation["metrics"]["utility"],
                          "training_seconds": session.training_seconds}), flush=True)

    evaluation = session.train_to(args.target_jobs, progress)
    swapped = session.evaluate("swap_a")
    renamed = session.evaluate("joint_rename")
    if evaluation["utility_exact"] != renamed["utility_exact"]:
        raise AssertionError("consistent symbol renaming changed utility")
    for original, renamed_world in zip(evaluation["worlds"], renamed["worlds"]):
        if original["trace"] != renamed_world["trace"]:
            raise AssertionError("consistent symbol renaming changed action traces")
    stage = f"{session.jobs:06d}"
    checkpoint = args.out / f"checkpoint_{stage}.pt"
    checkpoint_started = time.perf_counter()
    checkpoint_hash = session.save(checkpoint)
    checkpoint_seconds = time.perf_counter() - checkpoint_started
    write_json(args.out / f"evaluation_{stage}.json", evaluation)
    write_json(args.out / f"swap_a_{stage}.json", swapped)
    write_json(args.out / f"joint_rename_{stage}.json", renamed)
    write_json(args.out / "learning_curve.json", session.eval_log)
    if session.batch_log:
        with (args.out / "batches.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(session.batch_log[0]))
            writer.writeheader()
            writer.writerows(session.batch_log)
    source_hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (Path(__file__), Path(__file__).with_name("learning_l1.py"),
                               Path(__file__).with_name("stateful.py"))}
    result = {"seed": args.seed, "arm": args.arm, "jobs": session.jobs,
              "updates": session.updates, "start_jobs": beginning_jobs,
              "started_at_utc": started_at, "stage_wall_seconds": time.perf_counter() - started,
              "checkpoint_seconds": checkpoint_seconds, "checkpoint_sha256": checkpoint_hash,
              "checkpoint": checkpoint.name, "source_sha256": source_hashes,
              "parameter_hashes": module_hashes(session.model), "runtime": session.runtime(),
              "evaluation": evaluation["metrics"], "per_fault": evaluation["per_fault"],
              "swap_a_utility_loss": evaluation["metrics"]["utility"] - swapped["metrics"]["utility"],
              "swap_a_changed_message_coverage": swapped["changed_message_coverage"],
              "joint_rename_identical": True,
              "command": [sys.executable, "-m", "etal.run_g1_l1", *sys.argv[1:]],
              "claim_scope": "G1-L1 development, 12-seed source learning without held-out folds; not full v0.4 G1 or G2"}
    write_json(args.out / f"result_{stage}.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
