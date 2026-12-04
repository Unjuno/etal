"""Analyze real G1-L0 artifacts without training or selecting successful seeds.

Usage: python scripts/analyze_g1_cohort.py --raw ARTIFACT_DIR --out OUTPUT_DIR

This is a source-N, greedy-policy development analysis. The independent unit is
the training seed. The finite evaluation worlds are enumerated conditions, not
additional independent learned models. Bootstrap intervals are descriptive.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction as Q
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np


ARM_ORDER = ("JOINT", "FS", "NC")
FAULTS = ("none", "pre", "ack")
BOOTSTRAP_SEED = 20261205
SCOPE = ("G1-L0 source-N development: frozen greedy policies on all 12 finite worlds; "
         "12 independent training seeds, no held-out folds, no adaptation/evolution "
         "or full-v0.4-G1/G2 claim")


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, rows):
    if not rows:
        Path(path).write_text("")
        return
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def close(actual, expected, context):
    if not math.isfinite(float(actual)) or not math.isclose(float(actual), float(expected), abs_tol=1e-11, rel_tol=0):
        raise ValueError(f"inconsistent or nonfinite value: {context}: {actual!r} != {expected!r}")


def stats(values):
    values = [float(v) for v in values]
    if not values or not all(map(math.isfinite, values)):
        raise ValueError("empty or nonfinite statistic")
    return {"n": len(values), "mean": statistics.mean(values),
            "median": statistics.median(values), "min": min(values), "max": max(values)}


def canonical_partition(codebook):
    seen = {}
    return tuple(seen.setdefault(word, len(seen)) for word in codebook)


def verify_manifest(raw, allow_missing_checkpoints=False):
    path = raw / "artifact_manifest.json"
    if not path.exists():
        return {"present": False, "verified_files": 0, "missing_checkpoint_files": []}
    manifest = read_json(path)
    checked, omitted = 0, []
    for relative, expected in sorted(manifest.items()):
        target = (raw / relative).resolve()
        if not target.is_relative_to(raw.resolve()):
            raise ValueError("manifest path escapes the artifact directory")
        if not target.exists() and allow_missing_checkpoints and target.suffix == ".pt":
            omitted.append(relative)
            continue
        if not target.is_file():
            raise ValueError(f"missing artifact: {relative}")
        if isinstance(expected, dict):
            if target.stat().st_size != expected["bytes"]:
                raise ValueError(f"size mismatch: {relative}")
            expected_hash = expected["sha256"]
        else:
            expected_hash = expected
        digest = hashlib.sha256()
        with target.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected_hash:
            raise ValueError(f"hash mismatch: {relative}")
        checked += 1
    return {"present": True, "verified_files": checked,
            "missing_checkpoint_files": omitted,
            "scope": "available artifact bytes; omitted checkpoints are not claimed verified"}


def verify_evaluation(evaluation, config):
    """Recompute finite score aggregation from saved per-world public traces."""
    worlds = evaluation["worlds"]
    if sorted(w["world_index"] for w in worlds) != list(range(12)):
        raise ValueError("evaluation does not enumerate exactly the twelve worlds")
    totals = defaultdict(Q)
    fault_totals = {fault: defaultdict(Q) for fault in FAULTS}
    fault_mass = defaultdict(Q)
    all_mass = Q(0)
    for world in worlds:
        p = Q(world["probability"])
        fault = world["fault_evaluator_only"]
        if p <= 0 or fault not in FAULTS:
            raise ValueError("invalid world probability or fault")
        all_mass += p
        fault_mass[fault] += p
        trace = world.get("trace")
        if trace is not None:
            if len(trace) > config["max_calls"]:
                raise ValueError("trace exceeds call budget")
            actions = [item["action"] for item in trace]
            if "FINALIZE" in actions[:-1]:
                raise ValueError("trace continues after finalization")
            counts = {
                "calls": len(actions),
                "writes": sum(a.startswith("WRITE_") for a in actions),
                "inspections": sum(a.startswith("INSPECT_") for a in actions),
                "repairs": sum(a.startswith("REPAIR_") for a in actions),
            }
            for key, value in counts.items():
                close(world[key], value, f"trace {key}")
            expected_success = int(bool(actions) and actions[-1] == "FINALIZE"
                                   and world["final_counts"] == [1, 1])
            close(world["success"], expected_success, "explicit finalization success")
        expected_safe = int(bool(world["success"]) and not bool(world["hazard"]))
        close(world["safe_success"], expected_safe, "safe_success")
        frame = bytes.fromhex(world["frame_hex"])
        if len(frame) < 2 or frame[0] != 0 or frame[1] != len(frame) - 2:
            raise ValueError("invalid serialized frame")
        if frame[2:].decode("ascii") != world["message"]:
            raise ValueError("frame and message disagree")
        utility = (Q(int(world["success"]))
                   - Q(str(config["irreversible_damage_penalty"])) * int(world["hazard"])
                   - Q(str(config["write_cost"])) * int(world["writes"])
                   - Q(str(config["inspect_cost"])) * int(world["inspections"])
                   - Q(str(config["repair_cost"])) * int(world["repairs"])
                   - Q(str(config["byte_cost"])) * len(frame))
        if utility != Q(world["utility_exact"]):
            raise ValueError("per-world score differs from independent cost accumulation")
        for key in ("success", "safe_success", "hazard", "calls", "writes", "inspections", "repairs"):
            value = Q(int(world[key]))
            totals[key] += p * value
            fault_totals[fault][key] += p * value
        totals["utility"] += p * utility
        fault_totals[fault]["utility"] += p * utility
    if all_mass != 1:
        raise ValueError("world probabilities do not sum to one")
    for key, value in totals.items():
        close(evaluation["metrics"][key], value, f"weighted {key}")
    if totals["utility"] != Q(evaluation["utility_exact"]):
        raise ValueError("aggregate rational utility mismatch")
    for fault in FAULTS:
        for key, value in fault_totals[fault].items():
            close(evaluation["per_fault"][fault][key], value / fault_mass[fault], f"{fault}/{key}")
    return dict(totals)


def load_run(directory, result_path, protocol):
    result = read_json(result_path)
    stage = int(result["jobs"])
    evaluation = read_json(directory / f"evaluation_{stage:06d}.json")
    swap = read_json(directory / f"swap_a_{stage:06d}.json")
    rename = read_json(directory / f"joint_rename_{stage:06d}.json")
    for candidate in (evaluation, swap, rename):
        for key in ("seed", "arm", "jobs", "updates"):
            if candidate[key] != result[key]:
                raise ValueError(f"run identity mismatch: {key}")
        verify_evaluation(candidate, protocol["environment"])
    for original, renamed in zip(evaluation["worlds"], rename["worlds"]):
        if original["trace"] != renamed["trace"] or original["utility_exact"] != renamed["utility_exact"]:
            raise ValueError("joint renaming did not preserve the evaluated behavior")
    if evaluation["utility_exact"] != rename["utility_exact"]:
        raise ValueError("joint renaming changed aggregate value")
    for key, value in evaluation["metrics"].items():
        close(result["evaluation"][key], value, f"result/evaluation {key}")
    original_by_world = {w["world_index"]: w for w in evaluation["worlds"]}
    changed_coverage = Q(0)
    for swapped_world in swap["worlds"]:
        index = swapped_world["world_index"]
        original = original_by_world[index]
        paired = original_by_world[((index // 3) ^ 2) * 3 + index % 3]
        if swapped_world["message"] != paired["message"]:
            raise ValueError("swap_a did not use the paired receipt's message")
        changed_coverage += Q(original["probability"]) * (original["message"] != swapped_world["message"])
        if len(bytes.fromhex(original["frame_hex"])) != len(bytes.fromhex(swapped_world["frame_hex"])):
            raise ValueError("message intervention changed wire cost")
    close(swap["changed_message_coverage"], changed_coverage, "actual swap coverage")
    loss = Q(evaluation["utility_exact"]) - Q(swap["utility_exact"])
    close(result["swap_a_utility_loss"], loss, "stored swap loss")
    codebook = evaluation.get("codebook", [original_by_world[i * 3]["message"] for i in range(4)])
    partition = canonical_partition(codebook)
    if "code_partition" in evaluation and tuple(evaluation["code_partition"]) != partition:
        raise ValueError("partition is not the canonical code equivalence relation")
    basic = all(evaluation["per_fault"][fault]["safe_success"] >= 0.95 for fault in FAULTS)
    communication = changed_coverage == 1 and loss >= Q(1, 50)
    row = {
        "seed": int(result["seed"]), "arm": result["arm"], "jobs": stage,
        "updates": int(result["updates"]),
        **{key: evaluation["metrics"][key] for key in
           ("utility", "safe_success", "success", "hazard", "calls", "writes", "inspections", "repairs")},
        "utility_exact": evaluation["utility_exact"],
        **{f"safe_success_{fault}": evaluation["per_fault"][fault]["safe_success"] for fault in FAULTS},
        "basic_pass": basic, "communication_pass": communication,
        "swap_a_loss": float(loss), "swap_a_loss_exact": str(loss),
        "swap_a_coverage": float(changed_coverage),
        "codebook": json.dumps(codebook, separators=(",", ":")),
        "partition": json.dumps(partition, separators=(",", ":")),
        "distinct_messages": len(set(codebook)),
        "source_relevant_partition": partition == (0, 0, 1, 1),
        "sender_entropy": evaluation.get("sender_entropy"),
        "training_seconds_cumulative": result["runtime"]["training_seconds"],
        "evaluation_seconds_cumulative": result["runtime"]["evaluation_seconds"],
        "stage_wall_seconds": result["stage_wall_seconds"],
        "checkpoint_seconds": result["checkpoint_seconds"],
        "checkpoint_sha256": result["checkpoint_sha256"],
    }
    return row, result


def summarize_arms(rows):
    result = {}
    for stage in sorted({r["jobs"] for r in rows}):
        stage_result = {}
        for arm in ARM_ORDER:
            chosen = [r for r in rows if r["jobs"] == stage and r["arm"] == arm]
            partition_groups = defaultdict(list)
            for row in chosen:
                partition_groups[row["partition"]].append(row["seed"])
            stage_result[arm] = {
                "runs": len(chosen), "basic_pass_count": sum(r["basic_pass"] for r in chosen),
                "communication_pass_count": sum(r["communication_pass"] for r in chosen),
                "source_relevant_partition_count": sum(r["source_relevant_partition"] for r in chosen),
                "single_message_count": sum(r["distinct_messages"] == 1 for r in chosen),
                "distinct_partitions": len(partition_groups),
                "partition_distribution": [{"partition": json.loads(p), "count": len(seeds), "seeds": sorted(seeds)}
                                           for p, seeds in sorted(partition_groups.items())],
                **{metric: stats(r[metric] for r in chosen) for metric in
                   ("utility", "safe_success", "success", "hazard", "calls", "inspections", "repairs",
                    "swap_a_loss", "swap_a_coverage", "training_seconds_cumulative", "evaluation_seconds_cumulative")},
            }
        result[str(stage)] = stage_result
    return {"scope": SCOPE, "independent_unit": "training seed", "by_stage": result}


def paired_contrasts(rows, resamples):
    output, summary = [], {}
    for stage in sorted({r["jobs"] for r in rows}):
        lookup = {(r["seed"], r["arm"]): r for r in rows if r["jobs"] == stage}
        seeds = sorted({seed for seed, _ in lookup})
        rng = np.random.default_rng(np.random.SeedSequence([BOOTSTRAP_SEED, stage]))
        indices = rng.integers(0, len(seeds), size=(resamples, len(seeds)))
        stage_summary = {}
        for comparator in ("FS", "NC"):
            name = f"JOINT_minus_{comparator}"
            differences = {metric: [] for metric in ("utility", "safe_success", "hazard")}
            for seed in seeds:
                joint, control = lookup[(seed, "JOINT")], lookup[(seed, comparator)]
                row = {"seed": seed, "jobs": stage, "contrast": name}
                for metric in differences:
                    value = joint[metric] - control[metric]
                    differences[metric].append(value)
                    row[metric + "_difference"] = value
                row["utility_difference_exact"] = str(Q(joint["utility_exact"]) - Q(control["utility_exact"]))
                output.append(row)
            stage_summary[name] = {}
            for metric, values in differences.items():
                array = np.asarray(values, dtype=np.float64)
                bootstrap_means = array[indices].mean(axis=1)
                low, high = np.quantile(bootstrap_means, [0.025, 0.975], method="linear")
                stage_summary[name][metric] = {
                    **stats(values), "bootstrap_mean_interval_95": [float(low), float(high)],
                    "degenerate_empirical_distribution": len(set(values)) == 1,
                    "resamples": resamples, "resampling_unit": "paired training seed",
                    "seed": [BOOTSTRAP_SEED, stage],
                }
        summary[str(stage)] = stage_summary
    return output, {"scope": SCOPE, "by_stage": summary,
                    "interpretation": "Exploratory paired-seed percentile bootstrap, not a confirmatory test or exact coverage guarantee. Evaluation worlds are not resampled as independent models. Degenerate intervals do not establish population certainty or safety.",
                    "multiplicity": "Descriptive comparisons; no confirmatory p-values or multiplicity-adjusted inference"}


def ledger(raw, rows, result_objects, protocol):
    final_stage = max(r["jobs"] for r in rows)
    per_run, pairing = [], {}
    initial_hashes = {}
    numeric_fields = ("mean_return", "loss", "policy_loss", "critic_loss", "sender_loss",
                      "actor_entropy_sum", "sender_entropy", "gradient_norm_before_clip", "elapsed_seconds")
    for seed in protocol["seeds"]:
        for arm in protocol["arms"]:
            result = result_objects[(seed, arm, final_stage)]
            directory = raw / arm / str(seed)
            with (directory / "batches.csv").open() as handle:
                batches = list(csv.DictReader(handle))
            if len(batches) != result["updates"] or sum(int(b["batch_size"]) for b in batches) != final_stage:
                raise ValueError("training ledger does not match endpoint jobs/updates")
            initialization = read_json(directory / "initialization.json")
            initial_hashes[(seed, arm)] = initialization["initial_hashes"]
            previous = initialization["initial_hashes"]
            previous_jobs = previous_updates = 0
            for batch in batches:
                if batch["frozen_during_rollout"] != "True":
                    raise ValueError("unfrozen training batch")
                for field in numeric_fields:
                    if not math.isfinite(float(batch[field])):
                        raise ValueError(f"nonfinite batch metric: {field}")
                if int(batch["jobs"]) != previous_jobs + int(batch["batch_size"]):
                    raise ValueError("jobs ledger has a gap")
                if int(batch["updates"]) != previous_updates + 1 or int(batch["optimizer_steps"]) != 1:
                    raise ValueError("optimizer ledger has a gap")
                if int(batch["parameter_version_before"]) != previous_updates or int(batch["parameter_version_after"]) != previous_updates + 1:
                    raise ValueError("parameter-version ledger mismatch")
                for module in ("sender", "decoder", "actor"):
                    if batch["before_" + module] != previous[module]:
                        raise ValueError("parameter hash chain is discontinuous")
                previous = {module: batch["after_" + module] for module in ("sender", "decoder", "actor")}
                previous_jobs, previous_updates = int(batch["jobs"]), int(batch["updates"])
                if int(batch["actor_forward_rows"]) != protocol["environment"]["max_calls"] * int(batch["batch_size"]):
                    raise ValueError("actor processed-row accounting mismatch")
                if int(batch["message_bytes"]) != protocol["communication"]["per_job_bytes"][arm] * int(batch["batch_size"]):
                    raise ValueError("message byte accounting mismatch")
            if previous != result["parameter_hashes"]:
                raise ValueError("final parameter hashes differ from the ledger")
            pairing[(seed, arm)] = [batch["world_indices_sha256"] for batch in batches]
            run = {"seed": seed, "arm": arm, "training_jobs": final_stage,
                   "optimizer_updates": len(batches),
                   "actor_forward_rows": sum(int(b["actor_forward_rows"]) for b in batches),
                   "actor_valid_calls": sum(int(b["actor_valid_calls"]) for b in batches),
                   "sender_forward_rows": sum(int(b["sender_forward_rows"]) for b in batches),
                   "training_message_bytes": sum(int(b["message_bytes"]) for b in batches),
                   "training_seconds": result["runtime"]["training_seconds"],
                   "evaluation_seconds": result["runtime"]["evaluation_seconds"],
                   "stage_wall_seconds_sum": sum(r["stage_wall_seconds"] for r in rows if r["seed"] == seed and r["arm"] == arm),
                   "checkpoint_seconds_sum": sum(r["checkpoint_seconds"] for r in rows if r["seed"] == seed and r["arm"] == arm),
                   "evaluation_message_bytes": result["runtime"]["forward_counts"]["evaluation"]["serialized_message_bytes"],
                   "model_forward_calls": result["runtime"]["forward_counts"],
                   "hardware": {k: result["runtime"][k] for k in
                                ("cpu", "python", "torch", "numpy", "device", "dtype", "batch_size",
                                 "torch_threads", "torch_interop_threads", "clock_control", "allocated_parameters", "trainable_parameters")}}
            close(run["training_seconds"], sum(float(b["elapsed_seconds"]) for b in batches), "training timer sum")
            per_run.append(run)
        if any(initial_hashes[(seed, arm)] != initial_hashes[(seed, protocol["arms"][0])] for arm in protocol["arms"]):
            raise ValueError("initial parameters were not paired across arms")
        if any(pairing[(seed, arm)] != pairing[(seed, protocol["arms"][0])] for arm in protocol["arms"]):
            raise ValueError("world draws were not paired across arms")
    numeric = ("training_jobs", "optimizer_updates", "actor_forward_rows", "actor_valid_calls",
               "sender_forward_rows", "training_message_bytes", "training_seconds", "evaluation_seconds",
               "stage_wall_seconds_sum", "checkpoint_seconds_sum", "evaluation_message_bytes")
    totals = {key: sum(r[key] for r in per_run) for key in numeric}
    per_arm = {}
    for arm in protocol["arms"]:
        subset = [r for r in per_run if r["arm"] == arm]
        per_arm[arm] = {"totals": {key: sum(r[key] for r in subset) for key in numeric},
                        "run_distributions": {key: stats(r[key] for r in subset)
                                              for key in ("training_seconds", "evaluation_seconds", "stage_wall_seconds_sum", "actor_valid_calls")}}
    execution = read_json(raw / "execution_ledger.json")
    totals["subprocess_wall_seconds_sum"] = sum(float(r["wall_seconds"]) for r in execution)
    final = read_json(raw / "final_summary.json")
    totals["cohort_wall_seconds"] = final["cohort_wall_seconds"]
    return {"scope": SCOPE, "final_jobs_per_run": final_stage,
            "paired_initial_parameters": True, "paired_exogenous_worlds": True,
            "hash_chains_valid": True, "within_batch_frozen_flags_all_true": True,
            "totals": totals, "per_arm": per_arm, "per_run": per_run,
            "accounting_note": "Training/evaluation durations are cumulative at the final checkpoint and counted once per run. Stage wall times are summed across reached stages. Worker-time sums overlap in parallel and must not be added to cohort elapsed time; component timings must not be added again to stage wall time. Actor rows include inactive padding; valid tool calls are reported separately. Initial model deployment, actual network synchronization and FLOPs are unmeasured, not zero.",
            "speed_claim": "No CPU/GPU or inference-speed comparison; clocks uncontrolled"}


def curve_rows(raw, protocol):
    output = []
    for seed in protocol["seeds"]:
        for arm in protocol["arms"]:
            directory = raw / arm / str(seed)
            evaluations = [read_json(directory / "evaluation_000000.json"), *read_json(directory / "learning_curve.json")]
            seen = set()
            for evaluation in evaluations:
                jobs = evaluation["jobs"]
                if jobs in seen:
                    raise ValueError("duplicate learning-curve checkpoint")
                seen.add(jobs)
                verify_evaluation(evaluation, protocol["environment"])
                output.append({"seed": seed, "arm": arm, "jobs": jobs,
                               **{key: evaluation["metrics"][key] for key in
                                  ("utility", "safe_success", "hazard")}})
    return sorted(output, key=lambda r: (r["jobs"], ARM_ORDER.index(r["arm"]), r["seed"]))


def communication_diagnostics(raw, rows, protocol):
    """Post-hoc descriptions of SAVED greedy traces, without new inference."""
    final_stage = max(r["jobs"] for r in rows)
    joint_rows, world_rows, detail = [], [], []
    for seed in protocol["seeds"]:
        for arm in protocol["arms"]:
            directory = raw / arm / str(seed)
            base = read_json(directory / f"evaluation_{final_stage:06d}.json")
            for world in base["worlds"]:
                world_rows.append({
                    "seed": seed, "arm": arm, "jobs": final_stage,
                    "world_index": world["world_index"],
                    "initial_a": world["initial_counts"][0],
                    "initial_b": world["initial_counts"][1],
                    "fault_evaluator_only": world["fault_evaluator_only"],
                    "probability_exact": world["probability"], "message": world["message"],
                    "safe_success": world["safe_success"], "hazard": world["hazard"],
                    "utility_exact": world["utility_exact"],
                    "actions": json.dumps([x["action"] for x in world["trace"]], separators=(",", ":")),
                    "observations": json.dumps([x["observation"] for x in world["trace"]], separators=(",", ":")),
                })
            if arm != "JOINT":
                continue
            swapped = read_json(directory / f"swap_a_{final_stage:06d}.json")
            changed_traces, changed_utility, changed_success = [], [], []
            changed_trace_mass = Q(0)
            absolute_world_effect = Q(0)
            for original, altered in zip(base["worlds"], swapped["worlds"]):
                mass = Q(original["probability"])
                if original["trace"] != altered["trace"]:
                    changed_traces.append(original["world_index"])
                    changed_trace_mass += mass
                if original["safe_success"] != altered["safe_success"]:
                    changed_success.append(original["world_index"])
                effect = Q(original["utility_exact"]) - Q(altered["utility_exact"])
                absolute_world_effect += mass * abs(effect)
                if effect:
                    changed_utility.append({
                        "world_index": original["world_index"],
                        "probability_exact": original["probability"],
                        "baseline_minus_swap_utility_exact": str(effect),
                        "original_trace": original["trace"], "swapped_trace": altered["trace"],
                    })
            actions = sorted({event["action"] for w in base["worlds"] for event in w["trace"]})
            same_fault_invariance = all(
                len({json.dumps(w["trace"], sort_keys=True)
                     for w in base["worlds"] if w["fault_evaluator_only"] == fault}) == 1
                for fault in FAULTS)
            conditional_success = {}
            for initial_a in (0, 1):
                subset = [w for w in base["worlds"] if w["initial_counts"][0] == initial_a]
                total_mass = sum((Q(w["probability"]) for w in subset), Q(0))
                conditional_success[initial_a] = float(sum(
                    (Q(w["probability"]) * w["safe_success"] for w in subset), Q(0)) / total_mass)
            net_loss = Q(base["utility_exact"]) - Q(swapped["utility_exact"])
            codebook = base["codebook"]
            record = {
                "seed": seed, "jobs": final_stage,
                "codebook": json.dumps(codebook, separators=(",", ":")),
                "partition": json.dumps(base["code_partition"], separators=(",", ":")),
                "constant_greedy_codebook": len(set(codebook)) == 1,
                "a_only_greedy_partition": base["code_partition"] == [0, 0, 1, 1],
                "sender_entropy_nats": base["sender_entropy"],
                "sender_entropy_fraction_of_binary_maximum": base["sender_entropy"] / math.log(2),
                "actual_a_swap_message_coverage": swapped["changed_message_coverage"],
                "a_swap_trace_changed_world_count": len(changed_traces),
                "a_swap_trace_changed_probability_mass": float(changed_trace_mass),
                "a_swap_safe_success_changed_world_count": len(changed_success),
                "a_swap_utility_changed_world_count": len(changed_utility),
                "a_swap_net_utility_loss_exact": str(net_loss),
                "a_swap_mean_absolute_world_utility_effect_exact": str(absolute_world_effect),
                "zero_net_loss_with_nonzero_world_effects": net_loss == 0 and absolute_world_effect > 0,
                "same_fault_baseline_traces_identical": same_fault_invariance,
                "only_write_b_and_finalize_in_baseline": set(actions) <= {"WRITE_B", "FINALIZE"},
                "safe_success_given_initial_a_zero": conditional_success[0],
                "safe_success_given_initial_a_one": conditional_success[1],
                "baseline_actions_observed": json.dumps(actions, separators=(",", ":")),
            }
            joint_rows.append(record)
            detail.append({**record, "a_swap_trace_changed_world_indices": changed_traces,
                           "world_utility_changes": changed_utility})
    summary = {
        "scope": SCOPE, "analysis_status": "post-hoc descriptive saved-trace diagnosis; no new model inference or training",
        "jobs_per_run": final_stage,
        "constant_greedy_codebooks": sum(r["constant_greedy_codebook"] for r in joint_rows),
        "nonconstant_greedy_codebooks": sum(not r["constant_greedy_codebook"] for r in joint_rows),
        "a_only_greedy_partitions": sum(r["a_only_greedy_partition"] for r in joint_rows),
        "nonconstant_codebooks_with_same_fault_baseline_trace_invariance": sum(
            not r["constant_greedy_codebook"] and r["same_fault_baseline_traces_identical"] for r in joint_rows),
        "seeds_with_any_a_swap_trace_change": [r["seed"] for r in joint_rows if r["a_swap_trace_changed_world_count"]],
        "seeds_with_canceling_world_utility_effects": [r["seed"] for r in joint_rows if r["zero_net_loss_with_nonzero_world_effects"]],
        "sender_entropy_nats": stats(r["sender_entropy_nats"] for r in joint_rows),
        "binary_entropy_maximum_nats": math.log(2),
        "all_joint_baselines_only_write_b_and_finalize": all(r["only_write_b_and_finalize_in_baseline"] for r in joint_rows),
        "joint_safe_success_given_initial_a_zero": stats(r["safe_success_given_initial_a_zero"] for r in joint_rows),
        "joint_safe_success_given_initial_a_one": stats(r["safe_success_given_initial_a_one"] for r in joint_rows),
        "interpretation_limits": [
            "A constant greedy codebook does not imply collapse of the stochastic sender distribution; conditional sender entropy is reported separately.",
            "Zero average intervention loss is not equivalent to unchanged actions: positive and negative per-world effects can cancel.",
            "An A swap with unchanged message does not test response to an alternative symbol.",
            "Saved finite greedy traces do not establish absence of stochastic-policy sensitivity or behavior in untested worlds.",
            "The A-only partition label denotes exactly [0,0,1,1]; sufficient four-state FS encodings also contain A information but are not that partition.",
        ],
        "next_experiment_candidate_not_yet_run": {
            "control": "Fixed A-only one-symbol sender, a for initial A=0 and b for A=1, with the same three-byte frame, decoder/actor architecture, reward, initial seed pairing and training budget as JOINT.",
            "purpose": "Separate one-symbol receiver/exploration difficulty from jointly learned sender-receiver coordination. Current FS differs in both information supplied and message length.",
            "readout": "Retain each seed; compare per-fault safe success, A=0 completion, A-directed actions, sender entropy and per-world as well as aggregate message-intervention effects. Register new diagnostic hypotheses and gates before training.",
            "limits": "A successful fixed-A control would localize a joint-learning bottleneck; it would not by itself establish its optimization mechanism or language evolution.",
        },
        "per_seed": detail,
    }
    return joint_rows, world_rows, summary


def figures(out, rows, curves, protocol):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"JOINT": "#d8751e", "FS": "#236d86", "NC": "#7a7d84"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "svg.hashsalt": "etal-g1-l0-analysis"})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    for ax, metric, title in zip(axes, ("utility", "safe_success"),
                                ("Modeled utility", "Safe success probability")):
        for arm in ARM_ORDER:
            steps = sorted({r["jobs"] for r in curves if r["arm"] == arm})
            series = [[r[metric] for r in curves if r["arm"] == arm and r["jobs"] == step] for step in steps]
            if any(len(v) != len(protocol["seeds"]) for v in series):
                raise ValueError("incomplete seed coverage in learning curves")
            ax.fill_between(steps, [min(v) for v in series], [max(v) for v in series], color=colors[arm], alpha=0.12)
            ax.plot(steps, [statistics.median(v) for v in series], color=colors[arm], label=arm, linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("Completed training jobs per run")
        ax.set_ylabel("Normalized utility" if metric == "utility" else "Probability")
        ax.grid(alpha=0.2)
        if metric == "safe_success":
            ax.set_ylim(-0.03, 1.03)
        ax.legend(frameon=False)
    fig.suptitle("G1-L0 source-task learning: 12 seeds per arm", fontsize=15, weight="bold")
    fig.text(0.5, 0.01, "Lines: seed median. Bands: full seed range, not confidence intervals. Greedy evaluation of all 12 worlds; no adaptation trial.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    for suffix in ("png", "svg"):
        fig.savefig(out / f"learning_curves.{suffix}", dpi=160, metadata={"Date": None} if suffix == "svg" else {})
    plt.close(fig)

    final_stage = max(r["jobs"] for r in rows)
    final = [r for r in rows if r["jobs"] == final_stage]
    by_key = {(r["seed"], r["arm"]): r for r in final}
    seeds = sorted(protocol["seeds"])
    offsets = np.linspace(-0.11, 0.11, len(seeds))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    for ax, metric, title in zip(axes, ("utility", "safe_success"),
                                ("Final modeled utility", "Final safe success")):
        for seed, offset in zip(seeds, offsets):
            values = [by_key[(seed, arm)][metric] for arm in ARM_ORDER]
            ax.plot(np.arange(3) + offset, values, color="#c7c7c7", linewidth=0.7, alpha=0.65, zorder=1)
            for i, (arm, value) in enumerate(zip(ARM_ORDER, values)):
                ax.scatter(i + offset, value, color=colors[arm], s=31, edgecolors="white", linewidth=0.4, zorder=2)
        for i, arm in enumerate(ARM_ORDER):
            median = statistics.median(by_key[(seed, arm)][metric] for seed in seeds)
            ax.hlines(median, i - 0.23, i + 0.23, color="#182d43", linewidth=2.6, zorder=3)
        ax.set_xticks(range(3), ARM_ORDER)
        ax.set_title(title)
        ax.set_ylabel("Normalized utility" if metric == "utility" else "Probability")
        ax.set_xlim(-0.45, 2.45)
        ax.grid(axis="y", alpha=0.2)
        minimum = min(r[metric] for r in final)
        ax.set_ylim(min(-0.03, minimum - 0.05), 1.03)
    fig.suptitle(f"G1-L0 at {final_stage:,} jobs: every training seed retained", fontsize=15, weight="bold")
    fig.text(0.5, 0.025, "Dots: independent training seeds. Thin lines pair the same seed across arms. Dark bars: medians. No held-out or adaptation claim.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    for suffix in ("png", "svg"):
        fig.savefig(out / f"final_seed_results.{suffix}", dpi=160, metadata={"Date": None} if suffix == "svg" else {})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--allow-missing-checkpoints", action="store_true",
                        help="Analyze a compact copy with .pt weights omitted; record that omission")
    args = parser.parse_args()
    raw = args.raw.resolve()
    if not (raw / "cohort_start.json").exists():
        candidates = list(raw.rglob("cohort_start.json"))
        if len(candidates) != 1:
            raise ValueError("supply the directory of one complete cohort")
        raw = candidates[0].parent
    if args.bootstrap_samples < 1000:
        raise ValueError("use at least 1000 descriptive bootstrap resamples")
    if args.out.resolve().is_relative_to(raw):
        raise ValueError("write analysis outside the immutable raw artifact directory")
    args.out.mkdir(parents=True, exist_ok=True)
    start = read_json(raw / "cohort_start.json")
    protocol = start["protocol"]
    if protocol["id"] != "G1-L0-v1" or tuple(protocol["arms"]) != ARM_ORDER or len(protocol["seeds"]) != 12:
        raise ValueError("unexpected cohort protocol")
    integrity = verify_manifest(raw, args.allow_missing_checkpoints)
    final = read_json(raw / "final_summary.json")
    stages = sorted(int(p.stem.split("_")[-1]) for p in raw.glob("summary_*.json") if p.stem.split("_")[-1].isdigit())
    if not stages or stages[-1] != final["jobs_per_run"]:
        raise ValueError("incomplete final stage")
    rows, results = [], {}
    for stage in stages:
        for seed in protocol["seeds"]:
            for arm in protocol["arms"]:
                directory = raw / arm / str(seed)
                row, result = load_run(directory, directory / f"result_{stage:06d}.json", protocol)
                if row["seed"] != seed or row["arm"] != arm or row["jobs"] != stage:
                    raise ValueError("directory and run metadata disagree")
                rows.append(row)
                results[(seed, arm, stage)] = result
        selected = [r for r in rows if r["jobs"] == stage]
        basic = all(r["basic_pass"] for r in selected if r["arm"] in ("JOINT", "FS"))
        communication = all(r["communication_pass"] for r in selected if r["arm"] == "JOINT")
        recorded = read_json(raw / f"summary_{stage:06d}.json")
        if recorded["basic_skill_pass"] != basic or recorded["communication_pass"] != communication or recorded["readiness_pass"] != (basic and communication):
            raise ValueError("independently recomputed readiness differs from recorded decision")
    aggregate = summarize_arms(rows)
    contrast_rows, contrast_summary = paired_contrasts(rows, args.bootstrap_samples)
    costs = ledger(raw, rows, results, protocol)
    curves = curve_rows(raw, protocol)
    diagnostic_rows, world_rows, diagnostics = communication_diagnostics(raw, rows, protocol)
    write_csv(args.out / "per_seed.csv", rows)
    write_json(args.out / "per_arm.json", aggregate)
    write_csv(args.out / "paired_seed_contrasts.csv", contrast_rows)
    write_json(args.out / "paired_contrasts.json", contrast_summary)
    write_csv(args.out / "learning_curves.csv", curves)
    write_json(args.out / "compute_ledger.json", costs)
    write_csv(args.out / "joint_communication_diagnostics.csv", diagnostic_rows)
    write_csv(args.out / "final_world_traces.csv", world_rows)
    write_json(args.out / "communication_diagnostics.json", diagnostics)
    write_json(args.out / "validation.json", {"scope": SCOPE, "raw_manifest": integrity,
               "stage_rows": len(rows), "stages": stages, "per_stage_runs": 36,
               "independent_per_world_reaggregation": True,
               "exact_same_cost_swap_recomputed": True, "joint_renaming_traces_identical": True,
               "readiness_recomputed": True, "parameter_hash_chains": True,
               "paired_initial_weights": True, "paired_world_draws": True,
               "final_decision": final["decision"],
               "source_analysis_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    figures(args.out, rows, curves, protocol)
    artifacts = {p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                 for p in sorted(args.out.iterdir()) if p.is_file() and p.name != "analysis_manifest.json"}
    write_json(args.out / "analysis_manifest.json", artifacts)
    print(json.dumps({"decision": final["decision"], "stages": stages,
                      "per_seed_rows": len(rows), "training_jobs": costs["totals"]["training_jobs"],
                      "out": str(args.out), "scope": SCOPE}, indent=2))


if __name__ == "__main__":
    main()
