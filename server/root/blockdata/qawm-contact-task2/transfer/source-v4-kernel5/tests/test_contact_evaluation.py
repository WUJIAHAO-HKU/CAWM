"""Unit fixtures only: these are not actual experimental outcomes."""
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

from qawm_assembly.contact_physics_v1.contracts import VERSION, OBSERVATION_KEYS
from qawm_assembly.contact_physics_v1.evaluation import evaluate, profile, observation_fingerprint, PerceptionFailure
from qawm_assembly.contact_physics_v1.gates import GateError, PREREQUISITES, REQUIREMENTS
from qawm_assembly.contact_physics_v1.planner import PlannerConfig


def fixture_observation(episode=26040000, step=0):
    return dict(schema_version=VERSION, episode_id=episode, step=step,
                rgb=np.zeros((2, 512, 512, 3), dtype=np.uint8),
                camera_K=np.repeat(np.eye(3, dtype=np.float32)[None], 2, axis=0),
                camera_world_from_camera=np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0),
                robot_finger_positions=np.zeros((2, 3), np.float32),
                robot_finger_targets=np.zeros((2, 3), np.float32),
                robot_finger_velocities=np.zeros((2, 3), np.float32),
                robot_finger_radius=np.array([25e-6], np.float32),
                robot_ee_position=np.zeros(3, np.float32), robot_ee_velocity=np.zeros(3, np.float32),
                robot_yaw=np.zeros(1, np.float32), robot_aperture=np.zeros(1, np.float32),
                robot_aperture_velocity=np.zeros(1, np.float32), previous_action=np.zeros(5, np.float32),
                time_remaining=np.array([max(0, 1-step/300)], np.float32))


@dataclass
class ProductionBelief:
    hidden: torch.Tensor
    @property
    def geometry(self):
        return SimpleNamespace(position=torch.zeros(1, 3), radius=torch.full((1, 1), 25e-6),
                               table_normal=torch.tensor([[0., 0., 1.]]), table_offset=torch.zeros(1, 1),
                               goal=torch.zeros(1, 3), confidence=torch.ones(1, 1),
                               table_confidence=torch.ones(1, 1), goal_confidence=torch.ones(1, 1))
    def detach(self):
        return ProductionBelief(self.hidden.detach())
    def repeat_interleave(self, repeats):
        return ProductionBelief(self.hidden.repeat_interleave(repeats, dim=0))


@dataclass
class ProductionPrediction:
    rewards: torch.Tensor
    uncertainty: torch.Tensor


class ProductionModel(torch.nn.Module):
    """Deterministic stand-in for interface verification; never physics evidence."""
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.25]))
        self.observe_calls = 0
        self.predict_calls = 0
        self.last_proprio_keys = None
    def observe(self, images, cameras, proprio, previous_belief=None):
        self.observe_calls += 1
        self.last_proprio_keys = set(proprio)
        if previous_belief is None:
            hidden = self.weight.reshape(1, 1).expand(1, 128).clone()
        else:
            hidden = previous_belief.hidden + self.weight * 0.001
        return ProductionBelief(hidden)
    def predict(self, belief, actions, mode="hybrid"):
        self.predict_calls += 1
        rewards = -(actions.square().sum(-1)) * self.weight
        return ProductionPrediction(rewards, torch.zeros_like(actions[..., :3]))


class ProductionEnv:
    """Contains an early success to prove it cannot stop/select actions."""
    def __init__(self, early_done=None, success=True):
        self.actions = []
        self.early_done = early_done
        self.success = success
        self.reset_calls = 0
    def reset(self, seed):
        self.reset_calls += 1
        self.observation = fixture_observation(seed)
        return self.observation
    def step(self, action):
        self.actions.append(action.copy())
        index = len(self.actions)
        self.observation = dict(self.observation, step=index, previous_action=action.copy(),
                                time_remaining=np.array([max(0, 1-index/300)], np.float32))
        diagnostic = dict(success=self.success, lifted=True, lateral_travel_m=100e-6, airborne_travel_m=100e-6,
                          table_gap_m=0.0, finger_gaps_m=[20e-6, 20e-6],
                          object_velocity_m_s=[0.0, 0.0, 0.0], object_position_m=[9e9, 9e9, 9e9],
                          diagnostics_only=True)
        return self.observation, diagnostic, index == (self.early_done or 300)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory(prefix="contact_unit_fixture_")
        self.root = Path(self.temporary.name)
        self.source = "a" * 64
        (self.root / "source-manifest.json").write_text(json.dumps({"sha256": self.source}))
        (self.root / "gates").mkdir()
        for name in PREREQUISITES["evaluate"]:
            (self.root / "gates" / f"{name}.json").write_text(json.dumps(
                {"checks": {key: True for key in REQUIREMENTS[name]}, "passed": True,
                 "evidence": "UNIT TEST FIXTURE ONLY", "source_manifest_sha256": self.source}))
        self.model = ProductionModel()
        self.checkpoint = self.root / "fixture.pt"
        torch.save({"model": self.model.state_dict(), "source": "scratch_rgb_contact_world_model",
                    "updates": 1, "training_config": {"fixture": True}}, self.checkpoint)
        self.config = PlannerConfig(horizon=1, candidates=2, iterations=1, elites=1)
        self.kwargs = dict(checkpoint_path=self.checkpoint, source_manifest_sha256=self.source,
                           planner_config=self.config, reset_ids=[26040000])
    def tearDown(self):
        self.temporary.cleanup()

    def test_300_steps_ignore_success_and_quarantine_truth(self):
        env = ProductionEnv()
        result = evaluate(env, self.model, self.root, **self.kwargs)
        self.assertEqual(len(env.actions), 300)
        self.assertEqual(self.model.observe_calls, 300)
        self.assertNotIn("object_position_m", self.model.last_proprio_keys)
        self.assertTrue(result["complete"])
        self.assertEqual(result["episodes"], 1)
        self.assertEqual(result["success_rate"], 1.0)
        self.assertEqual(result["latency"]["count"], 300)
        self.assertEqual(result["steady_latency"]["count"], 299)
        self.assertGreater(result["first_policy_ms"], 0)
        self.assertIsNone(result["resources"]["process_gpu_memory_bytes"])
        with self.assertRaises(FileExistsError):
            evaluate(ProductionEnv(), self.model, self.root, **self.kwargs)

    def test_diagnostic_success_cannot_change_action_sequence(self):
        positive, negative = ProductionEnv(success=True), ProductionEnv(success=False)
        evaluate(positive, self.model, self.root, package_name="positive", **self.kwargs)
        result = evaluate(negative, self.model, self.root, package_name="negative", **self.kwargs)
        self.assertTrue(np.array_equal(positive.actions, negative.actions))
        self.assertEqual(result["success_rate"], 0.0)

    def test_early_done_has_no_endpoint_summary(self):
        env = ProductionEnv(early_done=3)
        with self.assertRaisesRegex(RuntimeError, "early environment"):
            evaluate(env, self.model, self.root, **self.kwargs)
        folder = self.root / "evaluation" / "hybrid"
        self.assertFalse((folder / "summary.json").exists())
        self.assertTrue((folder / "failure.json").exists())
        self.assertTrue((folder / "episode-26040000-incomplete.json").exists())

    def test_missing_gate_and_stale_checkpoint_fail_before_env_reset(self):
        env = ProductionEnv()
        path = self.root / "gates" / "prediction.json"
        saved = path.read_text()
        path.unlink()
        with self.assertRaises(GateError):
            evaluate(env, self.model, self.root, **self.kwargs)
        self.assertEqual(env.reset_calls, 0)
        path.write_text(saved)
        with torch.no_grad():
            self.model.weight.add_(1)
        with self.assertRaisesRegex(ValueError, "weights differ"):
            evaluate(env, self.model, self.root, **self.kwargs)
        self.assertEqual(env.reset_calls, 0)

    def test_unobservable_initial_geometry_fails_before_action(self):
        env = ProductionEnv()
        missing = SimpleNamespace(hidden=torch.zeros(1, 128), geometry=SimpleNamespace(
            position=torch.zeros(1, 3), radius=torch.zeros(1, 1),
            table_normal=torch.tensor([[0., 0., 1.]]), table_offset=torch.zeros(1, 1),
            goal=torch.zeros(1, 3), confidence=torch.zeros(1, 1),
            table_confidence=torch.ones(1, 1), goal_confidence=torch.ones(1, 1)))
        with patch.object(self.model, "observe", return_value=missing):
            with self.assertRaises(PerceptionFailure):
                evaluate(env, self.model, self.root, **self.kwargs)
        self.assertEqual(len(env.actions), 0)
        self.assertEqual(self.model.predict_calls, 0)
        record = json.loads((self.root / "evaluation" / "hybrid" / "episode-26040000-incomplete.json").read_text())
        self.assertEqual(record["failure_category"], "perception_failure")

    def test_unreserved_or_duplicate_reset_rejected(self):
        for ids in ([26010000], [26040000, 26040000], []):
            arguments = dict(self.kwargs, reset_ids=ids)
            with self.assertRaises(ValueError):
                evaluate(ProductionEnv(), self.model, self.root, **arguments)

    def test_fingerprint_validates_whitelist(self):
        observation = fixture_observation()
        baseline = observation_fingerprint(observation)
        observation["rgb"][0, 0, 0, 0] = 1
        self.assertNotEqual(baseline, observation_fingerprint(observation))
        observation["object_pose"] = np.zeros(3)
        with self.assertRaises(ValueError):
            observation_fingerprint(observation)

    def test_replay_profile_covers_observe_and_plan_and_raw_times(self):
        observations = [fixture_observation(26020000, index) for index in range(3)]
        data = {"obs__"+key: np.stack([observation[key] for observation in observations]) for key in OBSERVATION_KEYS}
        data["actions"] = np.zeros((2, 5), np.float32)
        metadata = {"reset_group": 26020000, "split": "holdout", "fixture_only": True}
        with patch("qawm_assembly.contact_physics_v1.evaluation.load_episode", return_value=(data, metadata)) as loader:
            result = profile(["unit_fixture.npz"], self.model, self.root, checkpoint_path=self.checkpoint,
                             source_manifest_sha256=self.source, planner_config=self.config,
                             max_actions=2, repetitions=2)
        self.assertEqual(self.model.observe_calls, 4)
        self.assertEqual(self.model.predict_calls, 4)
        self.assertEqual(len(result["raw"]), 4)
        self.assertTrue(all(row["policy_ms"] > 0 for row in result["raw"]))
        self.assertEqual(loader.call_args.kwargs["allowed_splits"], ("holdout", "development"))
        self.assertEqual(result["raw"][0]["input_sha256"], result["raw"][2]["input_sha256"])
        self.assertEqual(result["resources"]["resident_torch_parameter_count"], 1)


if __name__ == "__main__":
    unittest.main()
