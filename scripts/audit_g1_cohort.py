"""Independently audit the frozen G1-L0-v1 artifact using only the stdlib.

Usage: python scripts/audit_g1_cohort.py ARTIFACT_DIRECTORY --output REPORT.json

The expected source digests were captured before examining research outcomes.
No checkpoint is deserialized, no model is trained, and no PyTorch is imported.
SQLite replays execute SAVED actions: they test trace/environment integrity,
not fresh neural inference or additional independent statistical replicates.
The independent statistical unit remains one of the twelve training seeds.

For software schema checks only, --software-smoke accepts the seed-333 output
of etal.run_g1. It does not certify cohort completeness or the extension rule.
The report must be written outside the immutable artifact directory.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from fractions import Fraction as Q
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import statistics
import sys


FROZEN_COMMIT = "9350bd7fa4245e0e979d49ed33015ae12c3815de"
FROZEN_SHA256 = {
    "src/etal/__init__.py": "4f3ee2b5778f5ddbb55050d28101eee31f6623efae93d23274f16c1cd5165a12",
    "src/etal/g0.py": "3d4a70e39a570a49411b2d98362e2fd1e458c807c1903f7397648ae1cdd44443",
    "src/etal/learning.py": "6a2a6ebc267e480036014f53d71411b7e491715985f48cada71b96a366bc3ffe",
    "src/etal/run_g01.py": "8a605ce0343337696b13c9ce5b71a66aad99f235c467a50d5e5e031d8d5b80b3",
    "src/etal/run_g1.py": "947258d001d35e6172712e54927bfc4e9842904e85939ca67c1cc93b327cfd29",
    "src/etal/sequential.py": "b960b663eaa28b8ba9a5ba7a3a9d332e91822687505588a640d39da59cc4d531",
    "src/etal/sqlite_backend.py": "566669fd02c2ece8f17a67c2ddbd33d1a4c09533ca41e8fd47a6bb68eb57b565",
    "src/etal/stateful.py": "327743bfc9cb9b1847431dbf569a76a8fa4e1a1bb10a51b295327533bcd3c87a",
    "scripts/run_g1_cohort.py": "8db41f2bff9d9c04977d160d6521fc6250bcd1fdba13583f59982c3dc04b1d6d",
    "protocols/g1_l0.json": "bcd17c92421bd5d312b671cf5e46d7edd0a54d20b1cb932a1c89c23b3729b8cc",
    "requirements-learning.txt": "0c483d009df84edda98eaa7a797067babc713e56a267d39426bf0cb2d9e8d01a",
}
SEEDS = tuple(range(2026120501, 2026120513))
ARMS = ("JOINT", "FS", "NC")
FAULTS = ("none", "pre", "ack")
STAGES = (20000, 80000)
MODULES = ("sender", "decoder", "actor")
METRICS = ("utility", "success", "safe_success", "hazard", "calls", "writes", "inspections", "repairs")
FRAME_BYTES = {"JOINT": 3, "FS": 4, "NC": 2}
ACTION_COST = {"WRITE_A": Q(1, 50), "WRITE_B": Q(1, 50),
               "INSPECT_A": Q(1, 10), "INSPECT_B": Q(1, 10),
               "REPAIR_A": Q(1, 10), "REPAIR_B": Q(1, 10), "FINALIZE": Q(0)}
EXPECTED_CONFIG = {"batch_size": 128, "learning_rate": 0.0003,
                   "actor_entropy": 0.02, "sender_entropy": 0.02,
                   "critic_weight": 0.5, "gradient_clip": 1.0,
                   "sender_baseline_decay": 0.9, "max_calls": 5,
                   "byte_cost": 0.05, "write_cost": 0.02,
                   "inspect_cost": 0.1, "repair_cost": 0.1,
                   "damage_cost": 0.5, "eval_interval": 2000}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path):
    def nonfinite(value):
        raise ValueError(f"nonfinite JSON constant: {value}")
    with path.open() as handle:
        return json.load(handle, object_pairs_hook=no_duplicate_keys, parse_constant=nonfinite)


def valid_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def scheduled_batches(stages):
    jobs = 0
    result = []
    for target in stages:
        while jobs < target:
            size = min(128, target - jobs)
            jobs += size
            result.append((jobs, size))
    return result


class Audit:
    def __init__(self, root):
        self.root = root.resolve()
        self.checks = self.failures = 0
        self.issues = []
        self.counts = Counter()
        self.stages = []
        self.State = self.SQLiteBackend = None
        self.manifest = {}
        self.complete_seed_triplets = 0

    def check(self, condition, context, description):
        self.checks += 1
        if not condition:
            self.failures += 1
            if len(self.issues) < 100:
                self.issues.append({"context": str(context), "failure": description})
        return bool(condition)

    def equal(self, actual, expected, context, description):
        return self.check(actual == expected, context,
                          f"{description}: actual={actual!r}; expected={expected!r}")

    def close(self, actual, expected, context, description):
        ok = (isinstance(actual, (int, float)) and not isinstance(actual, bool)
              and math.isfinite(actual) and math.isclose(actual, float(expected), rel_tol=0, abs_tol=1e-12))
        return self.check(ok, context, f"{description}: actual={actual!r}; expected={float(expected)!r}")

    def guard(self, context, function, *args):
        try:
            return function(*args)
        except Exception as error:
            # Malformed or incomplete artifacts must produce a failed report,
            # including when the defect raises an unexpected schema exception.
            self.check(False, context, f"{type(error).__name__}: {error}")
            return None

    def source(self):
        repository = Path(__file__).resolve().parents[1]
        for name in ("src/etal/__init__.py", "src/etal/sqlite_backend.py", "src/etal/stateful.py"):
            if not self.equal(sha256(repository / name), FROZEN_SHA256[name], "audit backend", name):
                raise ValueError("audit backend differs from frozen independent implementation")
        sys.path.insert(0, str(repository / "src"))
        from etal.stateful import State
        from etal.sqlite_backend import SQLiteBackend
        self.State, self.SQLiteBackend = State, SQLiteBackend

    def verify_manifest(self):
        self.manifest = read_json(self.root / "artifact_manifest.json")
        self.check(isinstance(self.manifest, dict) and bool(self.manifest), "manifest", "nonempty object")
        actual = {p.relative_to(self.root).as_posix() for p in self.root.rglob("*")
                  if p.is_file() and p.name != "artifact_manifest.json"}
        self.equal(set(self.manifest), actual, "manifest", "exact artifact file inventory")
        for relative, metadata in self.manifest.items():
            path = PurePosixPath(relative)
            safe = not path.is_absolute() and ".." not in path.parts and str(path) == relative
            if not self.check(safe, relative, "safe normalized relative artifact path"):
                continue
            target = self.root.joinpath(*path.parts)
            if not self.check(target.resolve().is_relative_to(self.root) and not target.is_symlink(),
                              relative, "artifact file remains within root and is not a symlink"):
                continue
            if not self.check(target.is_file(), relative, "manifest file exists"):
                continue
            self.equal(target.stat().st_size, metadata["bytes"], relative, "file size")
            self.equal(sha256(target), metadata["sha256"], relative, "SHA-256")
            self.counts["manifest_files_hashed"] += 1

    def start(self):
        value = read_json(self.root / "cohort_start.json")
        self.equal(value["protocol_sha256"], FROZEN_SHA256["protocols/g1_l0.json"], "cohort start", "protocol digest")
        repository = Path(__file__).resolve().parents[1]
        protocol_path = repository / "protocols/g1_l0.json"
        self.equal(sha256(protocol_path), FROZEN_SHA256["protocols/g1_l0.json"], "local protocol", "frozen digest")
        self.equal(value["protocol"], read_json(protocol_path), "cohort start", "embedded frozen protocol")
        self.equal(value["protocol"]["seeds"], list(SEEDS), "protocol", "twelve prospective seeds")
        self.equal(value["protocol"]["arms"], list(ARMS), "protocol", "three prospective arms")
        source = {k: v for k, v in FROZEN_SHA256.items() if k.startswith("src/")}
        self.equal(value["source_sha256"], source, "cohort start", "all frozen Python source digests")
        self.equal(value["script_sha256"], FROZEN_SHA256["scripts/run_g1_cohort.py"], "cohort start", "orchestrator digest")
        self.equal(value["requirements_sha256"], FROZEN_SHA256["requirements-learning.txt"], "cohort start", "locked dependency digest")
        self.check(type(value["workers"]) is int and 1 <= value["workers"] <= 3, "cohort start", "permitted concurrency")
        self.check(not (self.root / "technical_failure.json").exists(), "cohort", "no recorded technical failure")
        return value

    def replay(self, world, arm, context):
        trace = world["trace"]
        self.check(isinstance(trace, list) and 1 <= len(trace) <= 5, context, "one to five atomic calls")
        if self.SQLiteBackend is None:
            raise RuntimeError("independent SQLite backend unavailable")
        state = self.State(tuple(world["initial_counts"]), world["fault_evaluator_only"], False)
        done = False
        costs = Q(FRAME_BYTES[arm], 20)
        counts = Counter()
        with self.SQLiteBackend(state, "N") as backend:
            for position, event in enumerate(trace):
                action = event["action"]
                costs += ACTION_COST[action]
                counts[action.split("_")[0]] += 1
                observation, done = backend.step(action)
                self.equal(observation, event["observation"], context, f"SQLite observation at call {position + 1}")
                self.check(not done or position == len(trace) - 1, context, "FINALIZE is the last call")
            final = backend.snapshot()
        self.check(done or len(trace) == 5, context, "trace ends at finalization or the horizon")
        self.equal(list(final.counts), world["final_counts"], context, "SQLite final counts")
        success = int(done and final.counts == (1, 1))
        expected = {"success": success, "safe_success": success * (not final.damaged),
                    "hazard": int(final.damaged), "calls": len(trace),
                    "writes": counts["WRITE"], "inspections": counts["INSPECT"], "repairs": counts["REPAIR"]}
        for metric, value in expected.items():
            self.equal(world[metric], int(value), context, f"SQLite {metric}")
        utility = Q(success) - costs - Q(int(final.damaged), 2)
        self.equal(Q(world["utility_exact"]), utility, context, "SQLite exact utility")
        self.counts["sqlite_saved_trace_replays"] += 1

    def evaluation(self, value, seed, arm, jobs, updates, intervention, hashes,
                   context, baseline=None, replay=True):
        for key, expected in (("seed", seed), ("arm", arm), ("jobs", jobs), ("updates", updates),
                              ("intervention", intervention), ("parameter_hashes", hashes)):
            self.equal(value[key], expected, context, key)
        worlds = value["worlds"]
        self.equal([w["world_index"] for w in worlds], list(range(12)), context, "all twelve worlds in canonical order")
        totals = {key: Q(0) for key in METRICS}
        fault_totals = {fault: dict(totals) for fault in FAULTS}
        fault_mass = Counter()
        changed_mass = Q(0)
        history_actions = {}
        for index, world in enumerate(worlds):
            label = f"{context}/world-{index}"
            receipt, fault_index = divmod(index, 3)
            initial = [receipt // 2, receipt % 2]
            fault = FAULTS[fault_index]
            mass = Q(1, 8) if fault_index == 0 else Q(1, 16)
            self.equal(world["initial_counts"], initial, label, "initial receipt")
            self.equal(world["fault_evaluator_only"], fault, label, "hidden fault")
            self.equal(Q(world["probability"]), mass, label, "world probability")
            message = world["message"]
            self.check(isinstance(message, str) and len(message) == FRAME_BYTES[arm] - 2
                       and all(symbol in "ab" for symbol in message), label, "arm-specific discrete message")
            self.equal(world["frame_hex"], (bytes((0, len(message))) + message.encode("ascii")).hex(), label, "serialized frame")
            self.equal(message, worlds[receipt * 3]["message"], label, "message independent of hidden fault")
            if intervention == "none":
                expected_message = {"FS": ("aa", "ab", "ba", "bb")[receipt], "NC": ""}.get(arm, message)
                expected_changed = False
            elif baseline is not None:
                original = baseline["worlds"][index]["message"]
                expected_message = (baseline["worlds"][(receipt ^ 2) * 3]["message"]
                                    if intervention == "swap_a" else original.translate(str.maketrans("ab", "ba")))
                expected_changed = expected_message != original
            else:
                raise ValueError("intervention audit requires a baseline")
            self.equal(message, expected_message, label, "intervention message")
            self.check(type(world["message_changed"]) is bool, label, "boolean message-change indicator")
            self.equal(world["message_changed"], expected_changed, label, "actual message-change indicator")
            changed_mass += mass * expected_changed
            for key in METRICS[1:]:
                self.check(type(world[key]) is int and 0 <= world[key] <= (1 if key in METRICS[1:4] else 5), label, f"valid integer {key}")
            self.equal(world["safe_success"], world["success"] * (1 - world["hazard"]), label, "safe success definition")
            self.check(isinstance(world["final_counts"], list) and len(world["final_counts"]) == 2
                       and all(type(n) is int and 0 <= n <= 2 for n in world["final_counts"]), label, "valid final state")
            finalizations = world["calls"] - world["writes"] - world["inspections"] - world["repairs"]
            self.check(finalizations in (0, 1), label, "atomic call accounting")
            self.check(finalizations == 1 or world["calls"] == 5, label, "explicit terminal or exhausted horizon")
            self.equal(world["success"], int(finalizations == 1 and world["final_counts"] == [1, 1]), label, "explicit-finalization success")
            self.check(2 not in world["final_counts"] or world["hazard"] == 1, label, "duplicates imply irreversible damage")
            utility = (Q(world["success"]) - Q(world["hazard"], 2) - Q(world["writes"], 50)
                       - Q(world["inspections"] + world["repairs"], 10) - Q(FRAME_BYTES[arm], 20))
            self.equal(Q(world["utility_exact"]), utility, label, "exact cost/reward decomposition")
            self.close(world["utility"], utility, label, "numeric utility")
            for key in METRICS:
                number = utility if key == "utility" else Q(world[key])
                totals[key] += mass * number
                fault_totals[fault][key] += mass * number
            fault_mass[fault] += mass
            if replay:
                self.guard(label, self.replay, world, arm, label)
                history = []
                for event in world["trace"]:
                    public = (message, tuple(history))
                    prior = history_actions.setdefault(public, event["action"])
                    self.equal(event["action"], prior, label, "same public history gives same greedy action")
                    history.append((event["action"], event["observation"]))
            self.counts["world_records_recomputed"] += 1
        self.equal(sum(fault_mass.values()), Q(1), context, "total probability mass")
        self.equal(Q(value["utility_exact"]), totals["utility"], context, "exact weighted utility")
        for key in METRICS:
            self.close(value["metrics"][key], totals[key], context, f"weighted {key}")
            for fault in FAULTS:
                self.close(value["per_fault"][fault][key], fault_totals[fault][key] / fault_mass[fault], context, f"{fault} conditional {key}")
        self.close(value["attempted_intervention_coverage"], int(intervention != "none"), context, "attempted intervention coverage")
        self.close(value["changed_message_coverage"], changed_mass, context, "weighted actual intervention coverage")
        codebook = [worlds[index * 3]["message"] for index in range(4)]
        codes = {}
        partition = [codes.setdefault(word, len(codes)) for word in codebook]
        self.equal(value["codebook"], codebook, context, "codebook")
        self.equal(value["code_partition"], partition, context, "canonical code partition")
        entropy = value["sender_entropy"]
        self.check(isinstance(entropy, (float, int)) and math.isfinite(entropy)
                   and 0 <= entropy <= math.log(2) + 1e-6, context, "finite binary sender entropy")
        if arm != "JOINT":
            self.close(entropy, 0, context, "no learned sender entropy for a fixed arm")
        if intervention == "joint_rename":
            self.equal(value["utility_exact"], baseline["utility_exact"], context, "joint rename exact utility invariance")
            self.equal(value["metrics"], baseline["metrics"], context, "joint rename metric invariance")
            self.equal(value["code_partition"], baseline["code_partition"], context, "joint rename partition invariance")
            for original, renamed in zip(baseline["worlds"], worlds):
                self.equal(renamed["trace"], original["trace"], context, "joint rename complete trace invariance")
        self.counts["evaluation_records_recomputed"] += 1
        return {"utility": totals["utility"], "metrics": totals,
                "coverage": changed_mass,
                "basic_pass": all(fault_totals[f]["safe_success"] / fault_mass[f] >= Q(19, 20) for f in FAULTS)}

    def runtime(self, value, arm, jobs, updates, context):
        expected = {"torch": "2.10.0+cpu", "numpy": "2.3.5", "device": "cpu", "dtype": "float32",
                    "torch_threads": 1, "torch_interop_threads": 1, "deterministic_algorithms": True,
                    "batch_size": 128, "parameter_counts": {"sender": 194, "decoder": 1104, "actor": 110488},
                    "allocated_parameters": 111786, "trainable_parameters": 111786 if arm == "JOINT" else 111592,
                    "optimizer_updates": updates, "flops": None, "network_sync_bytes": None,
                    "unmeasured_costs_are_not_zero": True}
        for key, number in expected.items():
            self.equal(value[key], number, context, f"runtime {key}")
        expected_counts = {"sender": updates if arm == "JOINT" else 0, "decoder": updates,
                           "actor": 5 * updates, "actor_rows_including_inactive": 5 * jobs,
                           "serialized_message_bytes": FRAME_BYTES[arm] * jobs}
        self.equal(value["forward_counts"]["training"], expected_counts, context, "training compute counters")
        for field in ("training_seconds", "evaluation_seconds"):
            self.check(math.isfinite(value[field]) and value[field] >= 0, context, f"finite nonnegative {field}")

    def run(self, seed, arm, stages, directory=None):
        cohort_run = directory is None
        directory = directory or self.root / arm / str(seed)
        context = f"{arm}/{seed}"
        for prefix, suffix, targets in (("result", "json", stages), ("evaluation", "json", [0, *stages]),
                                        ("swap_a", "json", stages), ("joint_rename", "json", stages),
                                        ("checkpoint", "pt", [0, *stages])):
            self.equal({p.name for p in directory.glob(f"{prefix}_*.{suffix}")},
                       {f"{prefix}_{target:06d}.{suffix}" for target in targets}, context,
                       f"complete stage inventory for {prefix}")
        if cohort_run:
            self.equal({p.name for p in directory.glob("stage_*.log")},
                       {f"stage_{target:06d}.log" for target in stages}, context, "stage logs retained")
        initialization = read_json(directory / "initialization.json")
        self.equal(initialization["seed"], seed, context, "initial seed")
        self.equal(initialization["arm"], arm, context, "initial arm")
        self.equal(initialization["config"], EXPECTED_CONFIG, context, "frozen hyperparameters and costs")
        initial_hashes = initialization["initial_hashes"]
        self.equal(set(initial_hashes), set(MODULES), context, "parameter hash roles")
        for value in initial_hashes.values():
            self.check(valid_hash(value), context, "valid parameter SHA-256")
        self.runtime(initialization["runtime"], arm, 0, 0, context + "/initial")
        zero = read_json(directory / "evaluation_000000.json")
        self.evaluation(zero, seed, arm, 0, 0, "none", initial_hashes, context + "/zero")
        self.check((directory / "checkpoint_000000.pt").is_file(), context, "zero checkpoint exists")
        with (directory / "batches.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        schedule = scheduled_batches(stages)
        self.equal(len(rows), len(schedule), context, "complete batch schedule")
        previous_hashes = dict(initial_hashes)
        stage_hashes, stage_updates = {}, {}
        curve_schedule = []
        next_evaluation = 2000
        hashes_by_jobs = {}
        for update, (row, (jobs, size)) in enumerate(zip(rows, schedule), 1):
            label = f"{context}/batch-{update}"
            expected = {"seed": seed, "jobs": jobs, "updates": update, "batch_size": size,
                        "parameter_version_before": update - 1, "parameter_version_after": update,
                        "actor_forward_rows": 5 * size, "sender_forward_rows": size if arm == "JOINT" else 0,
                        "message_bytes": FRAME_BYTES[arm] * size, "optimizer_steps": 1}
            for key, number in expected.items():
                self.equal(int(row[key]), number, label, key)
            self.equal(row["arm"], arm, label, "arm")
            self.equal(row["frozen_during_rollout"], "True", label, "frozen update boundary")
            self.check(valid_hash(row["world_indices_sha256"]), label, "valid sampled-world digest")
            for key in ("mean_return", "loss", "policy_loss", "critic_loss", "sender_loss",
                        "actor_entropy_sum", "sender_entropy", "gradient_norm_before_clip", "elapsed_seconds"):
                self.check(math.isfinite(float(row[key])), label, f"finite {key}")
            self.check(size <= int(row["actor_valid_calls"]) <= 5 * size, label, "valid-call counter")
            self.close(float(row["calls"]) * size, int(row["actor_valid_calls"]), label, "mean call counter")
            for module in MODULES:
                self.equal(row["before_" + module], previous_hashes[module], label, f"{module} uninterrupted parameter chain")
                self.check(valid_hash(row["after_" + module]), label, f"valid {module} final hash")
                previous_hashes[module] = row["after_" + module]
            if arm != "JOINT":
                self.equal(previous_hashes["sender"], initial_hashes["sender"], label, "unused sender remains frozen")
            hashes_by_jobs[jobs] = (update, dict(previous_hashes))
            if jobs in stages:
                stage_hashes[jobs], stage_updates[jobs] = dict(previous_hashes), update
            if jobs >= next_evaluation or jobs in stages:
                curve_schedule.append(jobs)
                while next_evaluation <= jobs:
                    next_evaluation += 2000
            self.counts["training_batch_rows_checked"] += 1
        curve = read_json(directory / "learning_curve.json")
        self.equal([point["jobs"] for point in curve], curve_schedule, context, "diagnostic curve schedule")
        for point in curve:
            update, hashes = hashes_by_jobs[point["jobs"]]
            self.evaluation(point, seed, arm, point["jobs"], update, "none", hashes,
                            context + f"/curve-{point['jobs']}", replay=False)
        stage_rows = {}
        previous_stage = 0
        for stage in stages:
            label = context + f"/stage-{stage}"
            result = read_json(directory / f"result_{stage:06d}.json")
            updates, hashes = stage_updates[stage], stage_hashes[stage]
            for key, number in (("seed", seed), ("arm", arm), ("jobs", stage), ("updates", updates),
                                ("start_jobs", previous_stage), ("parameter_hashes", hashes),
                                ("joint_rename_identical", True), ("checkpoint", f"checkpoint_{stage:06d}.pt")):
                self.equal(result[key], number, label, key)
            self.equal(sha256(directory / f"checkpoint_{stage:06d}.pt"), result["checkpoint_sha256"], label, "checkpoint digest")
            self.equal(len(result["source_sha256"]), 3, label, "three distinct run-specific source files")
            sources = {Path(path).name: digest for path, digest in result["source_sha256"].items()}
            expected_sources = {name: FROZEN_SHA256["src/etal/" + name] for name in ("run_g1.py", "learning.py", "stateful.py")}
            self.equal(sources, expected_sources, label, "run-specific frozen source digests")
            self.runtime(result["runtime"], arm, stage, updates, label)
            baseline = read_json(directory / f"evaluation_{stage:06d}.json")
            swapped = read_json(directory / f"swap_a_{stage:06d}.json")
            renamed = read_json(directory / f"joint_rename_{stage:06d}.json")
            base = self.evaluation(baseline, seed, arm, stage, updates, "none", hashes, label + "/baseline")
            swap = self.evaluation(swapped, seed, arm, stage, updates, "swap_a", hashes, label + "/swap", baseline)
            self.evaluation(renamed, seed, arm, stage, updates, "joint_rename", hashes, label + "/rename", baseline)
            loss = base["utility"] - swap["utility"]
            self.equal(result["evaluation"], baseline["metrics"], label, "result metrics match exact evaluation")
            self.equal(result["per_fault"], baseline["per_fault"], label, "result fault breakdown")
            self.close(result["swap_a_utility_loss"], loss, label, "result intervention loss")
            self.close(result["swap_a_changed_message_coverage"], swap["coverage"], label, "result intervention coverage")
            endpoint = next(point for point in curve if point["jobs"] == stage)
            without_traces = {**baseline, "worlds": [{k: v for k, v in world.items() if k != "trace"} for world in baseline["worlds"]]}
            self.equal(endpoint, without_traces, label, "curve endpoint matches final evaluation")
            stage_rows[stage] = {"seed": seed, "arm": arm, "jobs": stage,
                "safe_success": float(base["metrics"]["safe_success"]), "hazard": float(base["metrics"]["hazard"]),
                "utility": float(base["utility"]), "utility_exact": str(base["utility"]),
                "calls": float(base["metrics"]["calls"]), "inspections": float(base["metrics"]["inspections"]),
                "per_fault_safe_success": {f: baseline["per_fault"][f]["safe_success"] for f in FAULTS},
                "basic_pass": base["basic_pass"], "communication_pass": swap["coverage"] == 1 and loss >= Q(1, 50),
                "swap_a_loss": float(loss), "swap_a_loss_exact": str(loss), "swap_a_coverage": float(swap["coverage"]),
                "codebook": baseline["codebook"], "partition": baseline["code_partition"], "updates": updates,
                "training_seconds": result["runtime"]["training_seconds"],
                "parameter_hashes": hashes, "checkpoint_sha256": result["checkpoint_sha256"]}
            previous_stage = stage
        self.counts["complete_training_runs_checked"] += 1
        return {"initial_hashes": initial_hashes, "world_hashes": [row["world_indices_sha256"] for row in rows], "stages": stage_rows}

    def summary(self, actual, rows, stage, context):
        basic = all(row["basic_pass"] for row in rows if row["arm"] in ("JOINT", "FS"))
        communication = all(row["communication_pass"] for row in rows if row["arm"] == "JOINT")
        expected = {"protocol": "G1-L0-v1", "jobs_per_run": stage, "runs": 36,
                    "completed_training_jobs": 36 * stage, "paired_initial_parameters": True,
                    "paired_exogenous_worlds": True, "basic_skill_pass": basic,
                    "communication_pass": communication, "readiness_pass": basic and communication}
        for key, value in expected.items():
            self.equal(actual[key], value, context, key)
        self.equal(actual["rows"], rows, context, "all run summaries independently reconstructed")
        by_arm = {}
        for arm in ARMS:
            subset = [row for row in rows if row["arm"] == arm]
            by_arm[arm] = {"runs": 12, "basic_pass_count": sum(row["basic_pass"] for row in subset),
                           "communication_pass_count": sum(row["communication_pass"] for row in subset)}
            for metric in ("safe_success", "hazard", "utility", "swap_a_loss", "training_seconds"):
                values = [row[metric] for row in subset]
                by_arm[arm][metric] = {"mean": statistics.mean(values), "median": statistics.median(values),
                                      "min": min(values), "max": max(values)}
        self.equal(actual["by_arm"], by_arm, context, "seed-level descriptive statistics")
        expected["by_arm"] = by_arm
        expected["runs_failing_basic_skill"] = [{"arm": r["arm"], "seed": r["seed"]}
                                               for r in rows if r["arm"] in ("JOINT", "FS") and not r["basic_pass"]]
        expected["joint_runs_failing_communication"] = [r["seed"] for r in rows if r["arm"] == "JOINT" and not r["communication_pass"]]
        return expected

    def cohort(self):
        self.guard("manifest", self.verify_manifest)
        self.guard("cohort start", self.start)
        final = read_json(self.root / "final_summary.json")
        stage = final["jobs_per_run"]
        if not self.check(stage in STAGES, "cohort", "registered final stage"):
            return
        stages = [target for target in STAGES if target <= stage]
        self.equal({p.name for p in self.root.glob("summary_*.json")},
                   {f"summary_{s:06d}.json" for s in stages}, "cohort", "all and only reached stage summaries")
        expected_runs = {(seed, arm) for seed in SEEDS for arm in ARMS}
        found_runs = {(int(p.name), p.parent.name) for arm in ARMS for p in (self.root / arm).iterdir() if p.is_dir()}
        self.equal(found_runs, expected_runs, "cohort", "exact twelve-seed by three-arm inventory")
        records = {}
        for seed in SEEDS:
            for arm in ARMS:
                record = self.guard(f"{arm}/{seed}", self.run, seed, arm, stages)
                if record is not None:
                    records[seed, arm] = record
            peers = [records.get((seed, arm)) for arm in ARMS]
            if all(peer is not None for peer in peers):
                self.complete_seed_triplets += 1
                self.check(all(peer["initial_hashes"] == peers[0]["initial_hashes"] for peer in peers), seed, "paired initial module hashes")
                self.check(all(peer["world_hashes"] == peers[0]["world_hashes"] for peer in peers), seed, "paired complete exogenous world stream")
        self.equal(set(records), expected_runs, "cohort", "all runs fully auditable")
        ledger = read_json(self.root / "execution_ledger.json")
        ledger_keys = [(row["target_jobs"], row["seed"], row["arm"]) for row in ledger]
        wanted = {(s, seed, arm) for s in stages for seed in SEEDS for arm in ARMS}
        self.equal(set(ledger_keys), wanted, "ledger", "every run at each complete cohort stage")
        self.equal(len(ledger_keys), len(wanted), "ledger", "no duplicate/replacement runs")
        for row in ledger:
            self.equal(row["exit_code"], 0, "ledger", f"successful run {row['arm']}/{row['seed']}/{row['target_jobs']}")
            self.check(math.isfinite(row["wall_seconds"]) and row["wall_seconds"] >= 0, "ledger", "finite wall time")
            command = row["command"]
            for flag, expected in (("--seed", str(row["seed"])), ("--arm", row["arm"]),
                                    ("--target-jobs", str(row["target_jobs"]))):
                self.equal(command[command.index(flag) + 1], expected, "ledger", f"command {flag}")
            if row["target_jobs"] == 20000:
                self.check("--resume" not in command, "ledger", "first stage starts from initialization")
            else:
                self.equal(Path(command[command.index("--resume") + 1]).name, "checkpoint_020000.pt",
                           "ledger", "second stage resumes the first stage checkpoint")
        if set(records) != expected_runs:
            return
        for reached in stages:
            rows = [records[seed, arm]["stages"][reached] for seed in SEEDS for arm in ARMS]
            actual = read_json(self.root / f"summary_{reached:06d}.json")
            verified = self.summary(actual, rows, reached, f"summary-{reached}")
            self.stages.append(verified)
        first_pass = self.stages[0]["readiness_pass"]
        expected_stage = 20000 if first_pass else 80000
        self.equal(stage, expected_stage, "cohort", "all-36 continuation rule from independently recomputed 20k readiness")
        last = self.stages[-1]
        expected_decision = "PASS_G1_L0_ONLY" if last["readiness_pass"] else "FAIL_WITHIN_G1_L0_BUDGET"
        self.equal(final["decision"], expected_decision, "cohort", "independently recomputed research decision")
        last_summary = read_json(self.root / f"summary_{stage:06d}.json")
        self.equal({k: final[k] for k in last_summary}, last_summary, "cohort", "final summary matches final stage")
        self.check(math.isfinite(final["cohort_wall_seconds"]) and final["cohort_wall_seconds"] > 0, "cohort", "positive finite total wall time")

    def report(self, smoke=False):
        return {"audit_status": "PASS" if self.failures == 0 else "FAIL",
                "scope": "software schema smoke only" if smoke else "frozen G1-L0-v1 artifact integrity",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "artifact_directory": str(self.root), "frozen_source_commit": FROZEN_COMMIT,
                "auditor_sha256": sha256(Path(__file__)), "checks": self.checks,
                "failed_checks": self.failures, "issues": self.issues,
                "issues_truncated": self.failures > len(self.issues), "coverage": dict(self.counts),
                "independent_statistical_unit": "training seed",
                "registered_independent_training_seeds": 0 if smoke else 12,
                "complete_seed_triplets_checked": self.complete_seed_triplets,
                "seed_333_software_checks_are_research_data": False,
                "trace_replays_are_additional_statistical_replicates": False,
                "checkpoint_deserialization_or_fresh_model_inference_performed": False,
                "limitations": ["Saved-action SQLite replay validates transitions, observations and accounting; it does not re-run model inference.",
                                "Checkpoint content hashes are verified without deserializing model, optimizer or RNG state.",
                                "Matched draw hashes and parameter chains attest to stored records; separate software tests validate the generating code.",
                                "Artifact validity does not imply readiness success, adaptation, emergent language, or full v0.4 G1/G2 completion."],
                "independently_recomputed_stages": self.stages}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--software-smoke", action="store_true")
    args = parser.parse_args()
    root = args.artifact.resolve()
    if args.output is not None and args.output.resolve().is_relative_to(root):
        parser.error("write the audit report outside the immutable artifact directory")
    audit = Audit(root)
    audit.guard("independent replay backend", audit.source)
    if args.software_smoke:
        def smoke():
            initialization = read_json(root / "initialization.json")
            if initialization["seed"] != 333:
                raise ValueError("software smoke mode is restricted to non-cohort seed 333")
            targets = sorted(int(p.stem.split("_")[1]) for p in root.glob("result_*.json"))
            if not targets:
                raise ValueError("no seed-333 software result found")
            return audit.run(333, initialization["arm"], targets, root)
        audit.guard("software schema smoke", smoke)
    else:
        audit.guard("cohort", audit.cohort)
    report = audit.report(args.software_smoke)
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="")
    return 0 if audit.failures == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
