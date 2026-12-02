"""Independent endpoint at the public-triggered, fixed1s observation end."""
from dataclasses import asdict,replace
from fixed_endpoint_reference_v126 import CubeEndpointProtocol,evaluate_cube_episode as fixed_endpoint


def evaluate_cube_episode(rows,*,goal_center_m,source_center_m,cube_half_side_m,protocol=CubeEndpointProtocol(),termination=None):
    termination=termination or {}
    n=len(rows);required=protocol.stable_steps
    complete_window=bool(termination.get('termination_reason')=='public_completion_plus_fixed_observation'
        and termination.get('observation_controls')==required==10
        and termination.get('observation_required')==required
        and termination.get('trigger_uses_only_public_RGB_and_robot_state') is True
        and termination.get('trigger_control')==termination.get('task_controls')
        and n==termination.get('task_controls',-1)+required
        and required<=n<=protocol.decisions==300)
    if not complete_window:
        return dict(success=False,complete=False,reason=termination.get('termination_reason','missing_public_completion_record'),
            observed=n,maximum_controls=protocol.decisions,observation_controls=termination.get('observation_controls',0),
            protocol=asdict(protocol),termination_protocol='public-completion-fixed1s-v126')
    measured=fixed_endpoint(rows,goal_center_m=goal_center_m,source_center_m=source_center_m,
        cube_half_side_m=cube_half_side_m,protocol=replace(protocol,decisions=n))
    measured.update(protocol=asdict(protocol),actual_controls=n,task_controls=termination['task_controls'],
        observation_controls=required,termination_protocol='public-completion-fixed1s-v126',
        scope='Independent diagnostic scoring after public completion and exactly1s natural-physics observation')
    return measured
