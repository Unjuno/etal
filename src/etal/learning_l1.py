"""G1-L1: completed-episode neural learning on the G0-1 source task.

This optional module requires PyTorch. It does not import the exact planner and
does not use teacher actions, hidden-state actor features, or within-job updates.
The exact initial receipt sensor remains the explicitly limited G0-1 sensor.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import copy
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn

from .stateful import ACTIONS, FAULTS, State, initial_worlds

OBSERVATIONS = ("START", "OK", "TIMEOUT", "COUNT=0", "COUNT=1", "COUNT=2", "DONE")
ARMS = ("JOINT", "FS", "NC", "FIXED_A", "FIXED_B")
PAD = 2
START_ACTION = 7


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 128
    learning_rate: float = 0.0003
    actor_entropy: float = 0.02
    sender_entropy: float = 0.02
    critic_weight: float = 0.5
    gradient_clip: float = 1.0
    sender_baseline_decay: float = 0.9
    max_calls: int = 5
    byte_cost: float = 0.05
    write_cost: float = 0.02
    inspect_cost: float = 0.1
    repair_cost: float = 0.1
    damage_cost: float = 0.5
    eval_interval: int = 2000

    def __post_init__(self):
        if self.batch_size < 1 or self.max_calls != 5 or self.eval_interval < 1:
            raise ValueError("invalid G1-L1 batch/horizon/evaluation setting")
        if not 0 <= self.sender_baseline_decay < 1:
            raise ValueError("baseline decay must be in [0,1)")


def configure_cpu():
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch permits setting this only before interop work begins.
        if torch.get_num_interop_threads() != 1:
            raise
    torch.use_deterministic_algorithms(True)


class Sender(nn.Module):
    def __init__(self):
        super().__init__()
        self.receipts = nn.Embedding(4, 32)
        self.output = nn.Linear(32, 2)

    def forward(self, initial_receipt_index):
        return self.output(torch.tanh(self.receipts(initial_receipt_index)))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.symbols = nn.Embedding(3, 16)
        self.output = nn.Linear(32, 32)

    def forward(self, message_ids):
        return torch.tanh(self.output(self.symbols(message_ids).flatten(1)))


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.previous_action = nn.Embedding(8, 16)
        self.public_observation = nn.Embedding(7, 16)
        self.memory = nn.GRUCell(65, 160)
        self.actions = nn.Linear(160, len(ACTIONS))
        self.value = nn.Linear(160, 1)

    def forward(self, decoded_message, previous_action, public_observation,
                remaining_fraction, hidden):
        features = torch.cat((decoded_message,
                              self.previous_action(previous_action),
                              self.public_observation(public_observation),
                              remaining_fraction), dim=1)
        hidden = self.memory(features, hidden)
        return self.actions(hidden), self.value(hidden).squeeze(1), hidden


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.sender = Sender()
        self.decoder = Decoder()
        self.actor = Actor()

    def parameter_counts(self):
        return {name: sum(p.numel() for p in module.parameters())
                for name, module in (("sender", self.sender), ("decoder", self.decoder),
                                     ("actor", self.actor))}


def module_hashes(model):
    result = {}
    for name in ("sender", "decoder", "actor"):
        digest = hashlib.sha256()
        for key, tensor in sorted(getattr(model, name).state_dict().items()):
            digest.update(key.encode())
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        result[name] = digest.hexdigest()
    return result


def inverse_cdf(probabilities, uniforms):
    """One prescribed uniform per row, independent of the chosen actions."""
    return (uniforms[:, None] > probabilities.cumsum(dim=1)).sum(dim=1).clamp_max(
        probabilities.shape[1] - 1)


def serialize_messages(message_ids, payload_length):
    """Build actual uint8 version/length/ASCII frames and parse receiver IDs.

    These bytes are in-memory transport; no network transfer is claimed. The
    receiver gets detached parsed IDs, never a continuous sender activation.
    """
    frames = torch.zeros((len(message_ids), 2 + payload_length), dtype=torch.uint8)
    frames[:, 1] = payload_length
    if payload_length:
        frames[:, 2:] = message_ids[:, :payload_length].detach().to(torch.uint8) + 97
    parsed = torch.full_like(message_ids, PAD)
    if payload_length:
        parsed[:, :payload_length] = frames[:, 2:].to(torch.long) - 97
    return frames, parsed


class BatchEnv:
    """Vectorized evaluator/transport, not a receiver observation container.

    Private arrays are accessed only by sampling, sender initialization and
    independent scoring. Actor.forward receives public inputs only.
    """
    def __init__(self, world_indices, config=TrainConfig(), branch="N"):
        if branch not in ("N", "C", "F"):
            raise ValueError("invalid branch")
        self.config, self.branch = config, branch
        self.world_indices = np.asarray(world_indices, dtype=np.int64).copy()
        if self.world_indices.ndim != 1 or np.any((self.world_indices < 0) | (self.world_indices > 11)):
            raise ValueError("world indices must be a one-dimensional array in [0,11]")
        self.initial_receipts = self.world_indices // 3
        self._counts = np.column_stack((self.initial_receipts // 2, self.initial_receipts % 2))
        self._fault = self.world_indices % 3
        self._damage = np.zeros(len(self.world_indices), dtype=bool)
        self._active = np.ones(len(self.world_indices), dtype=bool)
        self._success = np.zeros(len(self.world_indices), dtype=bool)
        self._finalized = np.zeros(len(self.world_indices), dtype=bool)
        self._calls = np.zeros(len(self.world_indices), dtype=np.int64)
        self._actions = []

    @property
    def active(self):
        return self._active.copy()

    def snapshot(self, index):
        return State(tuple(int(x) for x in self._counts[index]),
                     FAULTS[int(self._fault[index])], bool(self._damage[index]))

    def step(self, actions):
        actions = np.asarray(actions, dtype=np.int64)
        if actions.shape != self._active.shape or np.any((actions < 0) | (actions >= 7)):
            raise ValueError("invalid actions")
        before = self._active.copy()
        observation = np.full(len(actions), 6, dtype=np.int64)
        reward = np.zeros(len(actions), dtype=np.float64)
        self._calls[before] += 1
        self._actions.append(np.where(before, actions, -1))
        for record in (0, 1):
            write = before & (actions == record)
            if np.any(write):
                pre = write & (self._fault == 1)
                commit = write & ~pre
                observation[write] = np.where(self._fault[write] == 0, 1, 2)
                append_record = 1 if self.branch == "C" else 0
                if record == append_record:
                    self._counts[commit, record] = np.minimum(2, self._counts[commit, record] + 1)
                else:
                    self._counts[commit, record] = np.maximum(1, self._counts[commit, record])
                self._damage[commit] |= self._counts[commit, record] == 2
                self._fault[write] = 0
                reward[write] -= self.config.write_cost
            inspect = before & (actions == 2 + record)
            observation[inspect] = 3 + self._counts[inspect, record]
            reward[inspect] -= self.config.inspect_cost
            repair = before & (actions == 4 + record)
            self._counts[repair, record] = 0
            observation[repair] = 1
            reward[repair] -= self.config.repair_cost
        finalize = before & (actions == 6)
        self._finalized[finalize] = True
        self._success[finalize] = np.all(self._counts[finalize] == 1, axis=1)
        reward[finalize] += self._success[finalize].astype(float)
        terminal = finalize | (before & (self._calls >= self.config.max_calls))
        reward[terminal] -= self.config.damage_cost * self._damage[terminal]
        self._active[terminal] = False
        return observation, reward, terminal

    def metrics(self):
        if np.any(self._active):
            raise RuntimeError("job metrics are available only after all jobs finish")
        actions = np.stack(self._actions)
        return {"success": self._success.copy(),
                "safe_success": self._success & ~self._damage,
                "hazard": self._damage.copy(), "calls": self._calls.copy(),
                "writes": ((actions == 0) | (actions == 1)).sum(axis=0),
                "inspections": ((actions == 2) | (actions == 3)).sum(axis=0),
                "repairs": ((actions == 4) | (actions == 5)).sum(axis=0)}


def messages_for(model, arm, receipts, uniforms=None, greedy=False):
    if arm not in ARMS:
        raise ValueError("invalid arm")
    messages = torch.full((len(receipts), 2), PAD, dtype=torch.long)
    if arm == "JOINT":
        log_probs = model.sender(receipts).log_softmax(dim=1)
        probabilities = log_probs.exp()
        symbols = probabilities.argmax(dim=1) if greedy else inverse_cdf(probabilities, uniforms)
        messages[:, 0] = symbols.detach()
        selected_log_prob = log_probs.gather(1, symbols[:, None]).squeeze(1)
        entropy = -(probabilities * log_probs).sum(dim=1)
        return messages, selected_log_prob, entropy
    if arm == "FS":
        messages[:, 0], messages[:, 1] = receipts // 2, receipts % 2
    elif arm == "FIXED_A":
        messages[:, 0] = receipts // 2
    elif arm == "FIXED_B":
        messages[:, 0] = receipts % 2
    zeros = torch.zeros(len(receipts))
    return messages, zeros, zeros


class TrainingSession:
    def __init__(self, seed, arm, config=TrainConfig()):
        if arm not in ARMS:
            raise ValueError("invalid arm")
        configure_cpu()
        self.seed, self.arm, self.config = int(seed), arm, config
        torch.manual_seed(self.seed)
        self.model = Model().float()
        if arm != "JOINT":
            self.model.sender.requires_grad_(False)
        self.optimizer = torch.optim.Adam(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=config.learning_rate, betas=(0.9, 0.999), eps=1e-8, foreach=False)
        self.environment_rng = np.random.default_rng(np.random.SeedSequence([self.seed, 100]))
        self.sender_rng = torch.Generator().manual_seed(self.seed + 10000000000)
        self.actor_rng = torch.Generator().manual_seed(self.seed + 20000000000)
        self.sender_baseline = torch.zeros(4)
        self.jobs = self.updates = self.parameter_version = 0
        self.active_jobs = 0
        self.batch_log, self.eval_log = [], []
        self.next_evaluation = config.eval_interval
        self.training_seconds = self.evaluation_seconds = 0.0
        self.forward_counts = {
            mode: {"sender": 0, "decoder": 0, "actor": 0,
                   "actor_rows_including_inactive": 0, "serialized_message_bytes": 0}
            for mode in ("training", "evaluation")}
        self.initial_hashes = module_hashes(self.model)
        self.initial_parameter_counts = self.model.parameter_counts()
        self._world_probabilities = np.array([float(p) for _, p in initial_worlds("N")])

    @property
    def payload_length(self):
        return {"JOINT": 1, "FS": 2, "NC": 0, "FIXED_A": 1, "FIXED_B": 1}[self.arm]

    def sample_worlds(self, batch_size):
        uniforms = self.environment_rng.random(batch_size)
        return np.minimum(11, (uniforms[:, None] > np.cumsum(self._world_probabilities)).sum(axis=1))

    def _rollout(self, worlds, training, intervention="none", model=None):
        if intervention not in ("none", "swap_a", "flip", "joint_rename"):
            raise ValueError("unknown intervention")
        if training and intervention != "none":
            raise ValueError("interventions are evaluation-only")
        model = self.model if model is None else model
        env = BatchEnv(worlds, self.config)
        batch_size = len(worlds)
        receipts = torch.tensor(env.initial_receipts, dtype=torch.long)
        # Every arm consumes one sender draw per world, even if it uses a fixed
        # message. Every arm consumes five actor draws, even after finalization.
        sender_u = torch.rand(batch_size, generator=self.sender_rng) if training else None
        actor_u = (torch.rand((self.config.max_calls, batch_size), generator=self.actor_rng)
                   if training else None)
        messages, sender_log_prob, sender_entropy = messages_for(
            model, self.arm, receipts, sender_u, greedy=not training)
        counters = self.forward_counts["training" if training else "evaluation"]
        counters["sender"] += int(self.arm == "JOINT")
        original_messages = messages.clone()
        if intervention == "swap_a":
            messages, _, _ = messages_for(model, self.arm, receipts ^ 2, greedy=True)
            counters["sender"] += int(self.arm == "JOINT")
        elif intervention in ("flip", "joint_rename"):
            messages = torch.where(messages < 2, 1 - messages, messages)
        frames, messages = serialize_messages(messages, self.payload_length)
        counters["serialized_message_bytes"] += frames.numel()
        decoded = model.decoder(messages)
        counters["decoder"] += 1
        previous_action = torch.full((batch_size,), START_ACTION, dtype=torch.long)
        observation = torch.zeros(batch_size, dtype=torch.long)
        hidden = torch.zeros(batch_size, 160)
        log_probs, values, entropies, masks, rewards, traces = [], [], [], [], [], []
        self.active_jobs = batch_size if training else self.active_jobs
        for step_index in range(self.config.max_calls):
            active = env.active
            remaining = torch.full((batch_size, 1), (self.config.max_calls - step_index) / self.config.max_calls)
            logits, value, hidden = model.actor(decoded, previous_action, observation, remaining, hidden)
            counters["actor"] += 1
            counters["actor_rows_including_inactive"] += batch_size
            log_probability = logits.log_softmax(dim=1)
            probability = log_probability.exp()
            actions = (probability.argmax(dim=1) if not training else
                       inverse_cdf(probability, actor_u[step_index]))
            public_obs, reward, terminal = env.step(actions.detach().numpy())
            if step_index == 0:
                reward -= self.config.byte_cost * (2 + self.payload_length)
            log_probs.append(log_probability.gather(1, actions[:, None]).squeeze(1))
            values.append(value)
            entropies.append(-(probability * log_probability).sum(dim=1))
            masks.append(torch.tensor(active, dtype=torch.float32))
            rewards.append(torch.tensor(reward, dtype=torch.float32))
            if not training:
                traces.append((actions.detach().numpy().copy(), public_obs.copy(), active.copy()))
            previous_action = actions.detach()
            observation = torch.tensor(public_obs, dtype=torch.long)
            if training:
                self.active_jobs = int(env.active.sum())
        if np.any(env.active):
            raise AssertionError("unfinished batch reached the learner")
        metrics = env.metrics()
        reward_tensor = torch.stack(rewards)
        returns = torch.flip(torch.cumsum(torch.flip(reward_tensor, dims=(0,)), dim=0), dims=(0,))
        return {"env": env, "receipts": receipts, "messages": messages,
                "original_messages": original_messages, "sender_log_prob": sender_log_prob,
                "sender_entropy": sender_entropy, "log_probs": torch.stack(log_probs),
                "values": torch.stack(values), "entropies": torch.stack(entropies),
                "masks": torch.stack(masks), "returns": returns, "rewards": reward_tensor,
                "metrics": metrics, "traces": traces}

    def train_batch(self, batch_size=None):
        batch_size = self.config.batch_size if batch_size is None else int(batch_size)
        if batch_size < 1 or self.active_jobs:
            raise RuntimeError("invalid batch or previous jobs still active")
        started = time.perf_counter()
        self.model.train()
        hashes_before = module_hashes(self.model)
        version_before = self.parameter_version
        worlds = self.sample_worlds(batch_size)
        world_indices_sha256 = hashlib.sha256(
            np.asarray(worlds, dtype="<i8").tobytes()).hexdigest()
        rollout = self._rollout(worlds, training=True)
        hashes_after_rollout = module_hashes(self.model)
        if hashes_before != hashes_after_rollout or version_before != self.parameter_version:
            raise AssertionError("parameters changed during unfinished-job rollout")
        if self.active_jobs:
            raise AssertionError("updates may only use a fully completed batch")
        advantage = rollout["returns"] - rollout["values"].detach()
        mask = rollout["masks"]
        policy_loss = -(rollout["log_probs"] * advantage * mask).sum() / batch_size
        critic_loss = ((rollout["values"] - rollout["returns"]) ** 2 * mask).sum() / batch_size
        actor_entropy = (rollout["entropies"] * mask).sum() / batch_size
        old_baseline = self.sender_baseline[rollout["receipts"]].clone()
        sender_advantage = rollout["returns"][0].detach() - old_baseline
        sender_loss = -(rollout["sender_log_prob"] * sender_advantage).mean()
        sender_entropy = rollout["sender_entropy"].mean()
        loss = (policy_loss + self.config.critic_weight * critic_loss
                - self.config.actor_entropy * actor_entropy
                + sender_loss - self.config.sender_entropy * sender_entropy)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("nonfinite loss; optimizer update rejected")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad], self.config.gradient_clip)
        if not bool(torch.isfinite(norm)):
            raise FloatingPointError("nonfinite gradient; optimizer update rejected")
        self.optimizer.step()
        if any(not bool(torch.isfinite(p).all()) for p in self.model.parameters()):
            raise FloatingPointError("nonfinite parameters after optimizer update")
        self.parameter_version += 1
        self.updates += 1
        self.jobs += batch_size
        with torch.no_grad():
            for receipt in range(4):
                observed = rollout["receipts"] == receipt
                if bool(observed.any()):
                    target = rollout["returns"][0][observed].mean()
                    decay = self.config.sender_baseline_decay
                    self.sender_baseline[receipt] = decay * self.sender_baseline[receipt] + (1 - decay) * target
        elapsed = time.perf_counter() - started
        self.training_seconds += elapsed
        record = {"seed": self.seed, "arm": self.arm, "jobs": self.jobs,
                  "updates": self.updates, "batch_size": batch_size,
                  "mean_return": float(rollout["returns"][0].mean()),
                  "loss": float(loss.detach()), "policy_loss": float(policy_loss.detach()),
                  "critic_loss": float(critic_loss.detach()), "sender_loss": float(sender_loss.detach()),
                  "actor_entropy_sum": float(actor_entropy.detach()),
                  "sender_entropy": float(sender_entropy.detach()),
                  "gradient_norm_before_clip": float(norm), "elapsed_seconds": elapsed,
                  "parameter_version_before": version_before,
                  "parameter_version_after": self.parameter_version,
                  "frozen_during_rollout": True,
                  "world_indices_sha256": world_indices_sha256,
                  "actor_forward_rows": self.config.max_calls * batch_size,
                  "actor_valid_calls": int(rollout["metrics"]["calls"].sum()),
                  "sender_forward_rows": batch_size if self.arm == "JOINT" else 0,
                  "message_bytes": batch_size * (2 + self.payload_length),
                  "optimizer_steps": 1,
                  **{key: float(np.mean(value)) for key, value in rollout["metrics"].items()},
                  **{"before_" + key: value for key, value in hashes_before.items()},
                  **{"after_" + key: value for key, value in module_hashes(self.model).items()}}
        self.batch_log.append(record)
        return record

    def train_to(self, target_jobs, progress=None):
        if int(target_jobs) != target_jobs or target_jobs < self.jobs:
            raise ValueError("target_jobs must be an integer at or beyond current jobs")
        while self.jobs < target_jobs:
            record = self.train_batch(min(self.config.batch_size, target_jobs - self.jobs))
            if self.jobs >= self.next_evaluation or self.jobs == target_jobs:
                result = self.evaluate(include_traces=False)
                self.eval_log.append(result)
                while self.next_evaluation <= self.jobs:
                    self.next_evaluation += self.config.eval_interval
                if progress is not None:
                    progress(record, result)
        return self.evaluate()

    def evaluate(self, intervention="none", include_traces=True):
        if self.active_jobs:
            raise RuntimeError("cannot evaluate before training jobs finish")
        started = time.perf_counter()
        hashes_before = module_hashes(self.model)
        was_training = self.model.training
        self.model.eval()
        model = self.model
        if intervention == "joint_rename":
            model = copy.deepcopy(self.model)
            with torch.no_grad():
                original = model.decoder.symbols.weight[:2].clone()
                model.decoder.symbols.weight[0].copy_(original[1])
                model.decoder.symbols.weight[1].copy_(original[0])
        with torch.no_grad():
            rollout = self._rollout(np.arange(12), training=False,
                                    intervention=intervention, model=model)
        env = rollout["env"]
        worlds = initial_worlds("N")
        records = []
        total = {key: Fraction(0) for key in ("utility", "success", "safe_success", "hazard",
                                            "calls", "writes", "inspections", "repairs")}
        by_fault = {fault: {key: Fraction(0) for key in total} for fault in FAULTS}
        fault_mass = {fault: Fraction(0) for fault in FAULTS}
        coverage = Fraction(0)
        cfg = self.config
        for index, (initial, probability) in enumerate(worlds):
            metrics = {key: int(value[index]) for key, value in rollout["metrics"].items()}
            utility = (Fraction(metrics["success"])
                       - Fraction(str(cfg.damage_cost)) * metrics["hazard"]
                       - Fraction(str(cfg.write_cost)) * metrics["writes"]
                       - Fraction(str(cfg.inspect_cost)) * metrics["inspections"]
                       - Fraction(str(cfg.repair_cost)) * metrics["repairs"]
                       - Fraction(str(cfg.byte_cost)) * (2 + self.payload_length))
            metrics["utility"] = utility
            for key, value in metrics.items():
                total[key] += probability * value
                by_fault[initial.pending_fault][key] += probability * value
            fault_mass[initial.pending_fault] += probability
            changed = not torch.equal(rollout["messages"][index], rollout["original_messages"][index])
            coverage += probability * changed
            message = "".join("ab"[int(s)] for s in rollout["messages"][index] if s < 2)
            item = {"world_index": index, "initial_counts": list(initial.counts),
                    "fault_evaluator_only": initial.pending_fault, "probability": str(probability),
                    "message": message, "frame_hex": (bytes((0, len(message))) + message.encode()).hex(),
                    "message_changed": changed, "final_counts": list(env.snapshot(index).counts),
                    **{key: float(value) if isinstance(value, Fraction) else value for key, value in metrics.items()},
                    "utility_exact": str(utility)}
            if include_traces:
                item["trace"] = [{"action": ACTIONS[int(actions[index])],
                                  "observation": OBSERVATIONS[int(observations[index])]}
                                 for actions, observations, active in rollout["traces"] if active[index]]
            records.append(item)
        codebook = [records[index * 3]["message"] for index in range(4)]
        partition_ids = {}
        code_partition = [partition_ids.setdefault(word, len(partition_ids)) for word in codebook]
        sender_entropy = sum(float(probability) * float(rollout["sender_entropy"][index])
                             for index, (_, probability) in enumerate(worlds))
        result = {"seed": self.seed, "arm": self.arm, "jobs": self.jobs,
                  "updates": self.updates, "intervention": intervention,
                  "metrics": {key: float(value) for key, value in total.items()},
                  "utility_exact": str(total["utility"]),
                  "per_fault": {fault: {key: float(value / fault_mass[fault]) for key, value in row.items()}
                                for fault, row in by_fault.items()},
                  "attempted_intervention_coverage": 0.0 if intervention == "none" else 1.0,
                  "changed_message_coverage": float(coverage),
                  "codebook": codebook, "code_partition": code_partition,
                  "sender_entropy": sender_entropy,
                  "parameter_hashes": hashes_before, "worlds": records}
        self.model.train(was_training)
        if hashes_before != module_hashes(self.model):
            raise AssertionError("evaluation mutated the trained parameters")
        self.evaluation_seconds += time.perf_counter() - started
        return result

    def save(self, path):
        if self.active_jobs:
            raise RuntimeError("cannot checkpoint unfinished jobs")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"format_version": 1, "seed": self.seed, "arm": self.arm,
                   "config": asdict(self.config), "model": self.model.state_dict(),
                   "optimizer": self.optimizer.state_dict(), "sender_baseline": self.sender_baseline,
                   "environment_rng_json": json.dumps(self.environment_rng.bit_generator.state),
                   "sender_rng": self.sender_rng.get_state(), "actor_rng": self.actor_rng.get_state(),
                   "torch_global_rng": torch.get_rng_state(), "jobs": self.jobs,
                   "updates": self.updates, "parameter_version": self.parameter_version,
                   "next_evaluation": self.next_evaluation, "batch_log": self.batch_log,
                   "eval_log": self.eval_log, "training_seconds": self.training_seconds,
                   "evaluation_seconds": self.evaluation_seconds,
                   "forward_counts": self.forward_counts,
                   "initial_hashes": self.initial_hashes, "torch_version": str(torch.__version__)}
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @classmethod
    def load(cls, path):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["format_version"] != 1:
            raise ValueError("unsupported checkpoint format")
        if payload["torch_version"] != str(torch.__version__):
            raise ValueError("resume requires the checkpoint's exact PyTorch version")
        session = cls(payload["seed"], payload["arm"], TrainConfig(**payload["config"]))
        session.model.load_state_dict(payload["model"])
        session.optimizer.load_state_dict(payload["optimizer"])
        session.sender_baseline.copy_(payload["sender_baseline"])
        session.environment_rng.bit_generator.state = json.loads(payload["environment_rng_json"])
        session.sender_rng.set_state(payload["sender_rng"])
        session.actor_rng.set_state(payload["actor_rng"])
        torch.set_rng_state(payload["torch_global_rng"])
        for name in ("jobs", "updates", "parameter_version", "next_evaluation", "batch_log",
                     "eval_log", "training_seconds", "evaluation_seconds", "initial_hashes", "forward_counts"):
            setattr(session, name, payload[name])
        return session

    def runtime(self):
        cpu = "unavailable"
        path = Path("/proc/cpuinfo")
        if path.exists():
            cpu = next((line.split(":", 1)[1].strip() for line in path.read_text().splitlines()
                        if line.startswith("model name")), cpu)
        return {"python": platform.python_version(), "torch": str(torch.__version__),
                "numpy": np.__version__, "platform": platform.platform(), "cpu": cpu,
                "device": "cpu", "dtype": "float32", "torch_threads": torch.get_num_threads(),
                "torch_interop_threads": torch.get_num_interop_threads(),
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "clock_control": "uncontrolled", "batch_size": self.config.batch_size,
                "parameter_counts": self.initial_parameter_counts,
                "allocated_parameters": sum(self.initial_parameter_counts.values()),
                "trainable_parameters": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                "training_seconds": self.training_seconds,
                "evaluation_seconds": self.evaluation_seconds,
                "forward_counts": self.forward_counts,
                "optimizer_updates": self.updates,
                "flops": None, "network_sync_bytes": None,
                "unmeasured_costs_are_not_zero": True}
