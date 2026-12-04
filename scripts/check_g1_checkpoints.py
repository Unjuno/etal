"""Reload final G1-L0 checkpoints and verify frozen inference on this host.

This is a portability/integrity check, not new training or new statistical units.
Run with the exact pinned CPU Torch/NumPy runtime and PYTHONPATH=src.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

from etal.learning import TrainingSession, module_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.raw.resolve()
    if args.output.resolve().is_relative_to(root):
        raise ValueError("write verification outside the immutable artifact")
    summary = json.loads((root / "final_summary.json").read_text())
    stage = summary["jobs_per_run"]
    records = []
    start = time.perf_counter()
    selected_fields = ("seed", "arm", "jobs", "updates", "intervention", "metrics",
                       "utility_exact", "per_fault", "attempted_intervention_coverage",
                       "changed_message_coverage", "codebook", "code_partition",
                       "parameter_hashes", "worlds")
    runtime = None
    for row in summary["rows"]:
        directory = root / row["arm"] / str(row["seed"])
        checkpoint = directory / f"checkpoint_{stage:06d}.pt"
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        session = TrainingSession.load(checkpoint)
        if runtime is None:
            current = session.runtime()
            runtime = {key: current[key] for key in (
                "python", "torch", "numpy", "platform", "cpu", "device", "dtype",
                "torch_threads", "torch_interop_threads", "deterministic_algorithms",
                "clock_control", "allocated_parameters")}
            runtime["evaluation_world_batch_size"] = 12
            runtime["checkpoint_training_batch_size"] = session.config.batch_size
        record = {"seed": row["seed"], "arm": row["arm"], "jobs": session.jobs,
                  "checkpoint_sha256": digest,
                  "checkpoint_hash_matches": digest == row["checkpoint_sha256"],
                  "parameter_hashes_match": module_hashes(session.model) == row["parameter_hashes"],
                  "interventions": {}}
        for intervention, prefix in (("none", "evaluation"), ("swap_a", "swap_a"),
                                     ("joint_rename", "joint_rename")):
            expected = json.loads((directory / f"{prefix}_{stage:06d}.json").read_text())
            actual = session.evaluate(intervention)
            mismatches = [key for key in selected_fields if actual[key] != expected[key]]
            record["interventions"][intervention] = {"matches": not mismatches,
                                                       "mismatched_fields": mismatches,
                                                       "worlds": len(actual["worlds"])}
        record["passed"] = (record["checkpoint_hash_matches"] and record["parameter_hashes_match"]
                            and all(x["matches"] for x in record["interventions"].values()))
        records.append(record)
    result = {"passed": all(x["passed"] for x in records), "checkpoints": len(records),
              "world_evaluations": sum(v["worlds"] for r in records for v in r["interventions"].values()),
              "seconds": time.perf_counter() - start, "verification_host": runtime,
              "scope": "Fresh checkpoint loading and greedy inference on the recorded verification host; no retraining and no additional independent seed samples.",
              "limitation": "Matching this host does not guarantee bit-identical training across arbitrary hardware or library versions. Sender entropy is not compared bit-for-bit across CPUs.",
              "records": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("passed", "checkpoints", "world_evaluations", "seconds")}))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
