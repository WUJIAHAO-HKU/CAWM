"""CPU qualification for approximate dynamics, never a real-world validation."""
from dataclasses import replace
import unittest

import torch

from qawm_assembly.contact_physics_v1.physics import (
    PhysicalState, PhysicsParams, PhysicsStepper, contact_geometry, rollout, step, validate_state,
)
from qawm_assembly.contact_physics_v1.calibration import ObservedTransition, fit_effective_parameters, qualify_fitted_dynamics


def make_state(batch=1, z=25e-6, dtype=torch.float64):
    position = torch.tensor([[0.0, 0.0, z]], dtype=dtype).repeat(batch, 1)
    return PhysicalState(position, torch.zeros(batch, 3, dtype=dtype),
                         torch.full((batch, 1), 25e-6, dtype=dtype),
                         torch.tensor([[[-200e-6, 0.0, z], [200e-6, 0.0, z]]], dtype=dtype).repeat(batch, 1, 1),
                         torch.zeros(batch, 2, 3, dtype=dtype),
                         torch.full((batch, 1), 25e-6, dtype=dtype),
                         torch.tensor([[0.0, 0.0, 1.0]], dtype=dtype).repeat(batch, 1),
                         torch.zeros(batch, 1, dtype=dtype), torch.zeros(batch, 3, dtype=dtype))


class ContactPhysicsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.action = torch.zeros(1, 5, dtype=torch.float64)
        self.fast = PhysicsParams(control_dt=0.002, solver_dt=0.00025)

    def test_freefall_matches_symplectic_solution_and_ignores_residual(self):
        state = make_state(z=0.1)
        state = replace(state, table_offset=torch.full((1, 1), -1.0, dtype=torch.float64))
        ordinary = step(state, self.action, self.fast)
        adversarial = step(state, self.action, self.fast, torch.full((1, 3, 3), 1e6, dtype=torch.float64))
        n, dt = ordinary.diagnostics["substeps"], ordinary.diagnostics["solver_dt"]
        expected = state.position[0, 2] - self.fast.gravity * dt * dt * n * (n + 1) / 2
        self.assertAlmostEqual(float(ordinary.state.position[0, 2]), float(expected), places=12)
        self.assertTrue(torch.equal(ordinary.state.position, adversarial.state.position))
        self.assertEqual(float(adversarial.diagnostics["applied_residual"].abs().sum()), 0.0)

    def test_stationary_support_and_no_adversarial_launch(self):
        state = make_state()
        for residual in (None, torch.full((1, 3, 3), 1e6, dtype=torch.float64),
                         torch.full((1, 3, 3), -1e6, dtype=torch.float64)):
            result = step(state, self.action, self.fast, residual)
            self.assertAlmostEqual(float(result.state.position[0, 2]), 25e-6, places=11)
            self.assertAlmostEqual(float(result.state.velocity[0, 2]), 0.0, places=11)
            self.assertLessEqual(float(result.diagnostics["max_penetration"].max()), 1e-12)

    def test_table_friction_is_dissipative_and_no_reverse(self):
        state = make_state()
        state.velocity[0, 0] = 1e-3
        result = step(state, self.action, self.fast)
        self.assertGreaterEqual(float(result.state.velocity[0, 0]), 0.0)
        self.assertLess(float(result.state.velocity[0, 0]), 1e-3)
        self.assertAlmostEqual(float(result.state.velocity[0, 1]), 0.0, places=12)

    def test_adhesion_requires_local_history_and_cannot_attract_remotely(self):
        params = replace(self.fast, gravity=0.0, adhesion_acceleration=2.0)
        state = make_state(z=25.2e-6)
        state.velocity[0, 2] = 1e-4
        no_history = step(state, self.action, params).state
        state.contact_prob[0, 2] = 1
        history = step(state, self.action, params).state
        self.assertLess(float(history.velocity[0, 2]), float(no_history.velocity[0, 2]))
        remote = replace(state, position=state.position + torch.tensor([[0.0, 0.0, 20e-6]], dtype=torch.float64))
        detached = step(remote, self.action, params).state
        self.assertAlmostEqual(float(detached.velocity[0, 2]), 1e-4, places=12)
        self.assertEqual(float(detached.contact_prob[0, 2]), 0.0)

    def test_squeeze_preload_supports_and_opening_detaches(self):
        state = make_state(z=100e-6)
        state.finger_positions[0, :, 0] = torch.tensor([-50e-6, 50e-6])
        targets = state.finger_positions.clone()
        targets[0, :, 0] = torch.tensor([-45e-6, 45e-6])
        state = replace(state, finger_targets=targets, contact_prob=torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float64))
        held = step(state, self.action, self.fast).state
        self.assertGreater(float(held.position[0, 2]), 95e-6)
        opening = self.action.clone()
        opening[0, 4] = 1
        released = step(held, opening, replace(self.fast, control_dt=0.3, solver_dt=0.001)).state
        self.assertLess(float(released.position[0, 2]), float(held.position[0, 2]))
        self.assertLessEqual(float(released.contact_prob[0, :2].sum()), 1.0)

    def test_positive_aperture_opens_and_yaw_rotates(self):
        state = make_state(z=1.0)
        params = replace(self.fast, gravity=0.0)
        action = self.action.clone()
        action[0, 4] = 1
        action[0, 3] = 1
        result = step(state, action, params).state
        before = torch.linalg.vector_norm(state.finger_positions[:, 1] - state.finger_positions[:, 0])
        after = torch.linalg.vector_norm(result.finger_positions[:, 1] - result.finger_positions[:, 0])
        self.assertGreater(float(after), float(before))
        self.assertGreater(float(result.finger_positions[0, 1, 1]), 0.0)

    def test_batch_matches_scalar_and_inputs_unchanged(self):
        state = make_state(batch=3)
        original = state.clone()
        actions = self.action.expand(3, -1).clone()
        result = step(state, actions, self.fast).state
        single = step(make_state(), self.action, self.fast).state
        self.assertTrue(torch.allclose(result.position, single.position.expand(3, -1)))
        self.assertTrue(torch.equal(state.position, original.position))
        self.assertTrue(torch.equal(state.contact_prob, original.contact_prob))

    def test_residual_gradients_are_finite(self):
        state = make_state(z=25.2e-6)
        state.velocity[0, 2] = 1e-4
        state.contact_prob[0, 2] = 1
        residual = torch.zeros(1, 3, 3, dtype=torch.float64, requires_grad=True)
        result = step(state, self.action, replace(self.fast, gravity=0.0), residual)
        loss = result.state.position.square().sum() + result.state.velocity.square().sum()
        loss.backward()
        self.assertIsNotNone(residual.grad)
        self.assertTrue(torch.isfinite(residual.grad).all())

    def test_moving_grip_converges_and_respects_nonpenetration(self):
        state = make_state(z=100e-6)
        state.finger_positions[0, :, 0] = torch.tensor([-50e-6, 50e-6])
        targets = state.finger_positions.clone()
        targets[0, :, 0] = torch.tensor([-45e-6, 45e-6])
        state = replace(state, finger_targets=targets, contact_prob=torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float64))
        action = self.action.clone()
        action[0, 2] = 1
        fine = step(state, action, PhysicsParams(solver_dt=1 / 1920))
        coarse = step(state, action, PhysicsParams(solver_dt=1 / 960))
        self.assertLess(float((fine.state.position - coarse.state.position).norm()), 5e-9)
        self.assertLess(float(fine.diagnostics["max_penetration"].max()), 1e-9)
        self.assertAlmostEqual(float(fine.state.position[0, 2]), 102e-6, delta=5e-9)
        self.assertAlmostEqual(float(fine.state.velocity[0, 2]), 20e-6, delta=1e-9)

    def test_landing_cannot_tunnel_through_table(self):
        state = make_state(z=100e-6)
        state.velocity[0, 2] = -1.0
        result = step(state, self.action, PhysicsParams(control_dt=0.01, solver_dt=0.01))
        self.assertGreaterEqual(float(result.state.position[0, 2]), 25e-6 - 1e-12)
        self.assertGreaterEqual(float(result.state.velocity[0, 2]), -1e-12)

    def test_nonunit_plane_normal_preserves_offset_semantics(self):
        state = make_state(z=125e-6)
        state = replace(state, table_normal=torch.tensor([[0.0, 0.0, 2.0]], dtype=torch.float64),
                        table_offset=torch.tensor([[200e-6]], dtype=torch.float64))
        gaps, normals, _ = contact_geometry(state)
        self.assertAlmostEqual(float(gaps[0, 2]), 0.0, places=12)
        self.assertAlmostEqual(float(normals[0, 2].norm()), 1.0, places=12)
        result = step(state, self.action, self.fast)
        self.assertAlmostEqual(float(result.state.position[0, 2]), 125e-6, places=12)

    def test_state_geometry_gradients_are_finite(self):
        state = make_state(z=100e-6)
        state.position.requires_grad_()
        state.radius.requires_grad_()
        result = step(state, self.action, self.fast)
        loss = result.state.position.square().sum() + result.state.velocity.square().sum()
        loss.backward()
        self.assertTrue(torch.isfinite(state.position.grad).all())
        self.assertTrue(torch.isfinite(state.radius.grad).all())

    def test_validation_wrapper_and_rollout(self):
        state = make_state()
        validate_state(state)
        with self.assertRaises(ValueError):
            validate_state(replace(state, radius=-state.radius))
        with self.assertRaises(ValueError):
            PhysicsParams(solver_dt=0)
        result = PhysicsStepper(self.fast)(state, self.action)
        self.assertEqual(result.state.position.shape, (1, 3))
        self.assertEqual(len(rollout(state, self.action[:, None].expand(-1, 2, -1), self.fast)), 2)

    def test_calibration_rejects_privileged_and_heldout_inputs(self):
        state = make_state()
        transition = ObservedTransition(state, self.action, state.position, state.velocity,
                                        torch.ones(1, 1, dtype=torch.float64), "train_000")
        for changed in (replace(transition, split="test"),
                        replace(transition, geometry_source="simulator_truth")):
            with self.assertRaises(ValueError):
                fit_effective_parameters([changed], self.fast)
        with self.assertRaises(ValueError):
            fit_effective_parameters([transition], self.fast, forbidden_reset_groups=["train_000"])
        report = fit_effective_parameters([transition], self.fast, {"friction": [0.2, 0.5, 0.8]})
        self.assertIn("friction", report.prior_only)
        self.assertEqual(report.params.friction, self.fast.friction)
        self.assertIn("not real-world calibration", report.qualification)

    def test_freeflight_drag_has_analytic_damping_and_no_residual_bypass(self):
        import math
        state = make_state(z=0.1)
        state.velocity[0] = torch.tensor([20e-6, -10e-6, 5e-6])
        params = replace(self.fast, gravity=0, linear_drag_rate=7.5)
        result = step(state, self.action, params, torch.full((1, 3, 3), 1e6, dtype=torch.float64))
        expected = state.velocity * math.exp(-params.linear_drag_rate*params.control_dt)
        self.assertTrue(torch.allclose(result.state.velocity, expected, atol=1e-14, rtol=1e-12))
        self.assertLess(float(result.state.velocity.square().sum()), float(state.velocity.square().sum()))
        self.assertEqual(float(result.diagnostics["applied_residual"].abs().sum()), 0)
        self.assertEqual(PhysicsParams().linear_drag_rate, 0)
        with self.assertRaises(ValueError):
            PhysicsParams(linear_drag_rate=-1)

    def test_drag_fit_uses_only_observed_training_motion(self):
        import math
        # Arbitrary analytic unit fixture (7.5/s), not simulator calibration data.
        state = make_state(z=0.1)
        state.velocity[0, 0] = 20e-6
        prior = replace(self.fast, gravity=0, control_dt=0.02, solver_dt=0.001)
        decay = math.exp(-7.5*prior.control_dt)
        next_velocity = state.velocity*decay
        next_position = state.position+state.velocity*(1-decay)/7.5
        transition = ObservedTransition(state, self.action, next_position, next_velocity,
                                        torch.ones(1, 1, dtype=torch.float64), "unit_train_drag")
        report = fit_effective_parameters([transition], prior, {"linear_drag_rate": [0, 7.5, 15]})
        self.assertEqual(report.params.linear_drag_rate, 7.5)
        self.assertLess(report.objective, report.prior_objective)
        self.assertIn("not qualified", report.numerical_convergence_status)

    def test_numerical_qualification_covers_listed_fitted_parameters(self):
        state = make_state(z=0.1)
        state.velocity[0, 0] = 20e-6
        transition = ObservedTransition(state, self.action, state.position, state.velocity,
                                        torch.ones(1, 1, dtype=torch.float64), "unit_train_convergence")
        zero_drag = replace(self.fast, gravity=0)
        fitted_drag = replace(zero_drag, linear_drag_rate=7.5)
        report = qualify_fitted_dynamics([transition], [zero_drag, fitted_drag])
        self.assertTrue(report["passed"])
        self.assertEqual(len(report["checks"]), 4)
        self.assertEqual(report["parameter_sets"][1]["linear_drag_rate"], 7.5)
        coarse_fall = replace(self.fast, solver_dt=self.fast.control_dt)
        failed = qualify_fitted_dynamics([transition], [coarse_fall])
        self.assertFalse(failed["passed"])
        with self.assertRaises(ValueError):
            qualify_fitted_dynamics([replace(transition, split="test")], [zero_drag])
        with self.assertRaises(ValueError):
            qualify_fitted_dynamics([transition], [zero_drag], forbidden_reset_groups=["unit_train_convergence"])


if __name__ == "__main__":
    unittest.main()
