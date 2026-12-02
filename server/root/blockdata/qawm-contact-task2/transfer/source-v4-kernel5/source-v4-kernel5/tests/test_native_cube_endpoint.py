"""Real unit productions only; not simulation trials or paper results."""
from copy import deepcopy
from dataclasses import replace
from Mini.contact_physics_v1.native_model.evaluation import CubeEndpointProtocol,evaluate_cube_episode


def records():
    return [dict(object_position_m=[150e-6,0.,25e-6],object_velocity_m_s=[0.,0.,0.],
        object_angular_velocity_rad_s=[0.,0.,0.],support_gap_m=0.,
        tool_minimum_surface_gap_m=50e-6,finger_contact_counts=[0,0],
        finger_adhesion_forces_n=[0.,0.]) for _ in range(20)]


def score(rows):
    return evaluate_cube_episode(rows,goal_center_m=[150e-6,0.,25e-6],
        source_center_m=[0.,0.,25e-6],cube_half_side_m=25e-6,
        protocol=replace(CubeEndpointProtocol(),decisions=20,stable_steps=5))


def test_stable_supported_and_withdrawn_is_success():
    assert score(records())['success']


def test_attached_object_at_goal_is_not_success():
    rows=records();rows[-1]['finger_contact_counts']=[1,0]
    assert not score(rows)['success']


def test_adhesive_nearcontact_at_goal_is_not_success():
    rows=records();rows[-1]['finger_adhesion_forces_n']=[4e-9,0.]
    assert not score(rows)['success']


def test_transient_success_and_incomplete_runs_are_not_success():
    rows=records();rows[-1]['object_position_m'][0]+=10e-6
    assert not score(rows)['success']
    assert not score(records()[:-1])['success']


def test_drift_and_rotation_are_part_of_stability():
    rows=records();rows[-1]['object_position_m'][0]+=3e-6
    assert not score(rows)['success']
    rows=records();rows[-1]['object_angular_velocity_rad_s']=[0.,0.,.1]
    assert not score(rows)['success']
