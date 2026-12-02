"""Synthetic unit fixtures only; not simulation trials or paper results."""
from copy import deepcopy
from dataclasses import replace
from Mini.contact_physics_v1.native_model.evaluation import CubeEndpointProtocol,evaluate_cube_episode


def records():
    rows=[dict(object_position_m=[150e-6,0.,25e-6],object_velocity_m_s=[0.,0.,0.],
        object_angular_velocity_rad_s=[0.,0.,0.],support_gap_m=0.,
        tool_minimum_surface_gap_m=50e-6,finger_contact_counts=[0,0],
        finger_adhesion_forces_n=[0.,0.]) for _ in range(20)]
    rows[0].update(object_position_m=[0.,0.,50e-6],support_gap_m=25e-6,
        tool_minimum_surface_gap_m=0.,finger_contact_counts=[1,1])
    return rows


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


def test_push_only_at_goal_is_not_pick_place_success():
    rows=records();rows[0]=deepcopy(rows[1])
    result=score(rows)
    assert not result['success'] and not result['stages']['lifted']
    assert result['metric_version']=='cube-lift-place-v2'


def test_legacy_placement_only_requires_explicit_protocol():
    rows=records();rows[0]=deepcopy(rows[1])
    protocol=replace(CubeEndpointProtocol(),decisions=20,stable_steps=5,
        require_lift=False,metric_version='cube-placement-v1')
    result=evaluate_cube_episode(rows,goal_center_m=[150e-6,0.,25e-6],
        source_center_m=[0.,0.,25e-6],cube_half_side_m=25e-6,protocol=protocol)
    assert result['success'] and result['metric_version']=='cube-placement-v1'


def test_lift_alone_cannot_replace_stable_released_target_placement():
    rows=records()
    for row in rows[-5:]:row['object_position_m']=[0.,0.,25e-6]
    result=score(rows)
    assert result['stages']['lifted'] and not result['success']
