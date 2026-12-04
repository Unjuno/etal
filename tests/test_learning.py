"""Independent G1-L0 software checks; only non-cohort seed 333 is used.

PyTorch is optional for the original standard-library G0 suite. These checks
test contracts and reproducibility, not a research success-rate threshold.
"""
import copy
from fractions import Fraction as Q
import importlib.util
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from etal.stateful import ACTIONS, FAULTS, State, all_states, initial_worlds
from etal.stateful import observation_index, sender_observation, step, success
from etal.sqlite_backend import SQLiteBackend

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import numpy as np
    import torch
    from etal.learning import (Actor, BatchEnv, OBSERVATIONS, PAD, START_ACTION,
                               TrainingSession, messages_for, module_hashes,
                               serialize_messages)


@unittest.skipUnless(HAS_TORCH, "optional G1 learning dependencies are not installed")
class TestLearningBoundaries(unittest.TestCase):
    """Structural information checks are not an OS isolation guarantee."""

    def assert_nested_equal(self, left, right):
        if isinstance(left, torch.Tensor):
            self.assertTrue(torch.equal(left, right))
        elif isinstance(left, dict):
            self.assertEqual(set(left), set(right))
            for key in left:
                self.assert_nested_equal(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.assert_nested_equal(a, b)
        else:
            self.assertEqual(left, right)

    def test_all_valid_state_action_transitions_match_finite_specification(self):
        states = tuple(all_states())
        checked = 0
        for branch in ("N", "C", "F"):
            for action_id, action in enumerate(ACTIONS):
                env = BatchEnv(np.zeros(len(states), dtype=int), branch=branch)
                # Evaluator-only construction of all valid recovery states.
                # No such arrays are supplied to the neural receiver.
                env._counts[:] = [state.counts for state in states]
                env._fault[:] = [FAULTS.index(state.pending_fault) for state in states]
                env._damage[:] = [state.damaged for state in states]
                observations, rewards, terminals = env.step(np.full(len(states), action_id))
                for row, state in enumerate(states):
                    expected, feedback, done = step(state, action, branch)
                    cost = (0.02 if action.startswith("WRITE") else
                            0.1 if action.startswith(("INSPECT", "REPAIR")) else 0)
                    reward = -cost + (int(success(expected)) - 0.5 * expected.damaged if done else 0)
                    self.assertEqual(env.snapshot(row), expected)
                    self.assertEqual(OBSERVATIONS[int(observations[row])], feedback)
                    self.assertEqual(bool(terminals[row]), done)
                    self.assertAlmostEqual(float(rewards[row]), reward, places=12)
                    checked += 1
        self.assertEqual(checked, 819)

    def test_timeout_persistence_repair_and_once_only_damage(self):
        env = BatchEnv(np.array([1, 2]))  # Both (0,0): pre-write versus lost ack.
        observations, rewards, done = env.step(np.array([0, 0]))
        self.assertEqual(observations.tolist(), [2, 2])
        self.assertEqual([env.snapshot(i).counts for i in range(2)], [(0, 0), (1, 0)])
        cumulative = rewards.copy()
        # Retrying the append record duplicates only the committed-but-unacked job.
        for action in (0, 4, 0, 6):
            _, reward, _ = env.step(np.array([action, action]))
            cumulative += reward
        self.assertEqual([env.snapshot(i).counts for i in range(2)], [(1, 0), (1, 0)])
        self.assertEqual(env.metrics()["hazard"].tolist(), [False, True])
        np.testing.assert_allclose(cumulative, [-0.16, -0.66], atol=1e-12)
        _, later_reward, later_done = env.step(np.array([6, 6]))
        np.testing.assert_array_equal(later_reward, [0.0, 0.0])
        np.testing.assert_array_equal(later_done, [False, False])
        self.assertEqual(env.metrics()["calls"].tolist(), [5, 5])

    def test_horizon_and_frame_cost_are_not_silent_success_or_double_charges(self):
        env = BatchEnv(np.array([9]))  # Goal already satisfied, but no FINALIZE.
        total = 0.0
        for _ in range(5):
            _, reward, _ = env.step(np.array([2]))
            total += float(reward[0])
        self.assertEqual(env.snapshot(0).counts, (1, 1))
        self.assertFalse(env.metrics()["success"][0])
        self.assertAlmostEqual(total, -0.5)
        session = TrainingSession(333, "JOINT")
        with torch.no_grad():
            session.model.actor.actions.weight.zero_()
            session.model.actor.actions.bias.zero_()
            session.model.actor.actions.bias[6] = 100.0
            rollout = session._rollout(np.arange(12), training=False)
        self.assertTrue(torch.equal(rollout["rewards"][1:], torch.zeros(4, 12)))
        self.assertEqual(rollout["metrics"]["calls"].tolist(), [1] * 12)
        # One quarter of worlds start complete; one 3-byte frame costs 0.15.
        self.assertEqual(session.evaluate()["utility_exact"], "1/10")

    def test_disjoint_parameters_and_integer_channel_stop_continuous_bypass(self):
        session = TrainingSession(333, "JOINT")
        model = session.model
        self.assertEqual(model.parameter_counts(), {"sender": 194, "decoder": 1104, "actor": 110488})
        parameter_ids = [{id(p) for p in module.parameters()}
                         for module in (model.sender, model.decoder, model.actor)]
        self.assertFalse(parameter_ids[0] & parameter_ids[1])
        self.assertFalse(parameter_ids[0] & parameter_ids[2])
        self.assertFalse(parameter_ids[1] & parameter_ids[2])
        messages, sender_log_probability, _ = messages_for(
            model, "JOINT", torch.arange(4), torch.tensor([0.1, 0.3, 0.6, 0.9]))
        self.assertEqual(messages.dtype, torch.long)
        self.assertFalse(messages.requires_grad)
        self.assertIsNone(messages.grad_fn)
        frames, delivered = serialize_messages(messages, 1)
        self.assertEqual(frames.dtype, torch.uint8)
        self.assertEqual(frames.numel(), 12)
        self.assertTrue(torch.equal(delivered, messages))
        decoded = model.decoder(delivered)
        logits, value, _ = model.actor(decoded, torch.full((4,), START_ACTION),
                                       torch.zeros(4, dtype=torch.long), torch.ones(4, 1),
                                       torch.zeros(4, 160))
        (logits.square().mean() + value.square().mean()).backward()
        self.assertTrue(all(p.grad is None for p in model.sender.parameters()))
        self.assertTrue(any(p.grad is not None for p in model.decoder.parameters()))
        model.zero_grad(set_to_none=True)
        (-sender_log_probability.mean()).backward()
        self.assertTrue(any(p.grad is not None for p in model.sender.parameters()))
        self.assertTrue(all(p.grad is None for p in model.decoder.parameters()))
        self.assertTrue(all(p.grad is None for p in model.actor.parameters()))

    def test_hidden_fault_cannot_change_initial_receiver_inputs(self):
        expected_signature = ["self", "decoded_message", "previous_action",
                              "public_observation", "remaining_fraction", "hidden"]
        self.assertEqual(list(inspect.signature(Actor.forward).parameters), expected_signature)
        session = TrainingSession(333, "JOINT")
        inputs = []
        handle = session.model.actor.register_forward_pre_hook(
            lambda module, args: inputs.append(tuple(t.detach().clone() for t in args)))
        result = session.evaluate()
        handle.remove()
        self.assertEqual(len(inputs), 5)
        for tensor in inputs[0]:
            for receipt in range(4):
                offset = receipt * 3
                self.assertTrue(torch.equal(tensor[offset], tensor[offset + 1]))
                self.assertTrue(torch.equal(tensor[offset], tensor[offset + 2]))
        # At every later decision, equal message/public history implies equal action.
        actions_by_public_history = {}
        for world in result["worlds"]:
            history = []
            for event in world["trace"]:
                key = (world["message"], tuple(history))
                self.assertEqual(actions_by_public_history.setdefault(key, event["action"]), event["action"])
                history.append((event["action"], event["observation"]))

    def test_parameters_and_sender_baseline_frozen_until_batch_completion(self):
        session = TrainingSession(333, "JOINT")
        hashes = module_hashes(session.model)
        baseline = session.sender_baseline.clone()
        version = session.parameter_version
        original_step = BatchEnv.step
        original_optimizer_step = session.optimizer.step
        seen_environments, optimizer_calls = [], []

        def checked_environment_step(environment, actions):
            self.assertEqual(module_hashes(session.model), hashes)
            self.assertTrue(torch.equal(session.sender_baseline, baseline))
            self.assertEqual(session.parameter_version, version)
            seen_environments.append(environment)
            return original_step(environment, actions)

        def checked_optimizer_step(*args, **kwargs):
            self.assertEqual(session.active_jobs, 0)
            self.assertFalse(seen_environments[-1].active.any())
            self.assertTrue(torch.equal(session.sender_baseline, baseline))
            optimizer_calls.append(True)
            return original_optimizer_step(*args, **kwargs)

        with patch.object(BatchEnv, "step", checked_environment_step), \
                patch.object(session.optimizer, "step", checked_optimizer_step):
            record = session.train_batch(32)
        self.assertEqual(len(seen_environments), 5)
        self.assertEqual(len(optimizer_calls), 1)
        self.assertEqual(session.parameter_version, version + 1)
        self.assertTrue(record["frozen_during_rollout"])
        self.assertNotEqual(module_hashes(session.model), hashes)
        self.assertFalse(torch.equal(session.sender_baseline, baseline))

    def test_initialization_exogenous_draws_and_random_streams_are_paired(self):
        sessions = [TrainingSession(333, arm) for arm in ("JOINT", "FS", "NC")]
        self.assertEqual([s.initial_hashes for s in sessions], [sessions[0].initial_hashes] * 3)
        worlds = [s.sample_worlds(128) for s in sessions]
        for other in worlds[1:]:
            np.testing.assert_array_equal(worlds[0], other)
        records = [s.train_batch(32) for s in sessions]
        self.assertEqual(len({r["world_indices_sha256"] for r in records}), 1)
        for other in sessions[1:]:
            self.assertTrue(torch.equal(sessions[0].actor_rng.get_state(), other.actor_rng.get_state()))
            self.assertTrue(torch.equal(sessions[0].sender_rng.get_state(), other.sender_rng.get_state()))
            self.assertEqual(json.dumps(sessions[0].environment_rng.bit_generator.state),
                             json.dumps(other.environment_rng.bit_generator.state))
            self.assertEqual(module_hashes(other.model)["sender"], other.initial_hashes["sender"])
        self.assertEqual([r["message_bytes"] for r in records], [96, 128, 64])
        self.assertEqual([r["actor_forward_rows"] for r in records], [160, 160, 160])

    def test_evaluation_and_joint_rename_preserve_learning_state(self):
        for arm in ("JOINT", "FS", "NC"):
            session = TrainingSession(333, arm)
            session.train_batch(32)
            before = {"hashes": module_hashes(session.model),
                      "baseline": session.sender_baseline.clone(),
                      "environment": json.dumps(session.environment_rng.bit_generator.state),
                      "sender": session.sender_rng.get_state().clone(),
                      "actor": session.actor_rng.get_state().clone(),
                      "global": torch.get_rng_state().clone(),
                      "optimizer": copy.deepcopy(session.optimizer.state_dict()),
                      "jobs": session.jobs, "updates": session.updates}
            ordinary = session.evaluate()
            session.evaluate("swap_a")
            renamed = session.evaluate("joint_rename")
            self.assertEqual(ordinary["utility_exact"], renamed["utility_exact"])
            self.assertEqual([w["trace"] for w in ordinary["worlds"]],
                             [w["trace"] for w in renamed["worlds"]])
            self.assertEqual(module_hashes(session.model), before["hashes"])
            self.assertTrue(torch.equal(session.sender_baseline, before["baseline"]))
            self.assertEqual(json.dumps(session.environment_rng.bit_generator.state), before["environment"])
            self.assertTrue(torch.equal(session.sender_rng.get_state(), before["sender"]))
            self.assertTrue(torch.equal(session.actor_rng.get_state(), before["actor"]))
            self.assertTrue(torch.equal(torch.get_rng_state(), before["global"]))
            self.assert_nested_equal(session.optimizer.state_dict(), before["optimizer"])
            self.assertEqual((session.jobs, session.updates), (before["jobs"], before["updates"]))

    def test_checkpoint_resume_preserves_same_boundary_learning(self):
        uninterrupted = TrainingSession(333, "JOINT")
        uninterrupted.train_to(512)
        partial = TrainingSession(333, "JOINT")
        partial.train_to(256)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            partial.save(path)
            resumed = TrainingSession.load(path)
            resumed.train_to(512)
        self.assertEqual(module_hashes(uninterrupted.model), module_hashes(resumed.model))
        self.assertTrue(torch.equal(uninterrupted.sender_baseline, resumed.sender_baseline))
        self.assert_nested_equal(uninterrupted.optimizer.state_dict(), resumed.optimizer.state_dict())
        self.assertEqual(json.dumps(uninterrupted.environment_rng.bit_generator.state),
                         json.dumps(resumed.environment_rng.bit_generator.state))
        self.assertTrue(torch.equal(uninterrupted.actor_rng.get_state(), resumed.actor_rng.get_state()))
        self.assertTrue(torch.equal(uninterrupted.sender_rng.get_state(), resumed.sender_rng.get_state()))
        self.assertEqual(uninterrupted.evaluate()["worlds"], resumed.evaluate()["worlds"])
        self.assertEqual((resumed.jobs, resumed.updates), (512, 4))

    def test_neural_policy_value_and_trace_match_independent_sqlite_execution(self):
        checked = 0
        for arm in ("JOINT", "FS", "NC"):
            session = TrainingSession(333, arm)
            session.train_batch(32)
            evaluation = session.evaluate()
            total = Q(0)
            for row, (initial, probability) in enumerate(initial_worlds("N")):
                receipt = observation_index(sender_observation(initial))
                with torch.no_grad():
                    ids, _, _ = messages_for(session.model, arm, torch.tensor([receipt]), greedy=True)
                    decoded = session.model.decoder(ids)
                    hidden = torch.zeros(1, 160)
                    previous, observed = torch.tensor([START_ACTION]), torch.tensor([0])
                    finalized = False
                    paid = Q(2 + session.payload_length, 20)
                    trace = []
                    with SQLiteBackend(initial, "N") as backend:
                        for remaining in range(5, 0, -1):
                            logits, _, hidden = session.model.actor(
                                decoded, previous, observed, torch.tensor([[remaining / 5]]), hidden)
                            action_id = int(logits.argmax(dim=1)[0])
                            action = ACTIONS[action_id]
                            feedback, finalized = backend.step(action)
                            trace.append({"action": action, "observation": feedback})
                            if action.startswith("WRITE"):
                                paid += Q(1, 50)
                            elif action.startswith(("INSPECT", "REPAIR")):
                                paid += Q(1, 10)
                            previous, observed = torch.tensor([action_id]), torch.tensor([OBSERVATIONS.index(feedback)])
                            if finalized:
                                break
                        final = backend.snapshot()
                    expected = Q(int(finalized and final.counts == (1, 1))) - Q(1, 2) * final.damaged - paid
                saved = evaluation["worlds"][row]
                self.assertEqual(trace, saved["trace"])
                self.assertEqual(str(expected), saved["utility_exact"])
                self.assertEqual(list(final.counts), saved["final_counts"])
                self.assertEqual(int(final.damaged), saved["hazard"])
                total += probability * expected
                checked += 1
            self.assertEqual(str(total), evaluation["utility_exact"])
        self.assertEqual(checked, 36)

    def test_partial_batches_cannot_update_evaluate_or_checkpoint(self):
        session = TrainingSession(333, "JOINT")
        session.active_jobs = 1
        with self.assertRaises(RuntimeError):
            session.train_batch()
        with self.assertRaises(RuntimeError):
            session.evaluate()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                session.save(Path(directory) / "forbidden.pt")


if __name__ == "__main__":
    unittest.main()
