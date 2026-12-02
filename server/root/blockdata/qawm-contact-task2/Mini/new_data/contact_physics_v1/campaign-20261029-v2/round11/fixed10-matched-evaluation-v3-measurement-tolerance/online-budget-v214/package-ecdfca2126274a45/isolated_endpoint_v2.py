"""Task-2 endpoint evaluator. Diagnostic truth is never a policy observation.

The fixed observation horizon must run in full: this module never terminates,
holds, recovers, or chooses actions. Protocol thresholds require development
freeze before any final test and are distinct from Task-1 AutoMate flags.
"""
from dataclasses import dataclass,asdict
import numpy as np


@dataclass(frozen=True)
class CubeEndpointProtocol:
    control_hz:int=10
    decisions:int=300
    stable_steps:int=10
    xy_tolerance_m:float=5e-6
    max_window_drift_m:float=2e-6
    support_gap_tolerance_m:float=.5e-6
    penetration_tolerance_m:float=.1e-6
    speed_tolerance_m_s:float=2e-6
    angular_speed_tolerance_rad_s:float=.05
    tool_clearance_m:float=20e-6
    lift_threshold_m:float=20e-6
    require_lift:bool=True
    metric_version:str="cube-lift-place-v2"


def evaluate_cube_episode(rows,*,goal_center_m,source_center_m,cube_half_side_m,
                          protocol=CubeEndpointProtocol()):
    if not 1<=protocol.stable_steps<=protocol.decisions:
        raise ValueError('Invalid fixed-horizon protocol')
    required=('object_position_m','object_velocity_m_s','object_angular_velocity_rad_s',
        'support_gap_m','tool_minimum_surface_gap_m','finger_contact_counts','finger_adhesion_forces_n')
    if len(rows)!=protocol.decisions:
        return dict(success=False,complete=False,reason='incomplete_fixed_horizon',
            observed=len(rows),required=protocol.decisions,protocol=asdict(protocol))
    for row in rows:
        if any(key not in row for key in required):
            raise ValueError('Endpoint evaluation requires isolated tool/contact diagnostics')
    goal=np.asarray(goal_center_m);source=np.asarray(source_center_m)
    position=np.asarray([r['object_position_m'] for r in rows],dtype=float)
    velocity=np.asarray([r['object_velocity_m_s'] for r in rows],dtype=float)
    angular=np.asarray([r['object_angular_velocity_rad_s'] for r in rows],dtype=float)
    gaps=np.asarray([r['support_gap_m'] for r in rows],dtype=float)
    clearance=np.asarray([r['tool_minimum_surface_gap_m'] for r in rows],dtype=float)
    contacts=np.asarray([r['finger_contact_counts'] for r in rows],dtype=int)
    forces=np.asarray([r['finger_adhesion_forces_n'] for r in rows],dtype=float)
    if not all(np.isfinite(x).all() for x in [position,velocity,angular,gaps,clearance,forces]):
        return dict(success=False,complete=True,reason='nonfinite_diagnostic',protocol=asdict(protocol))
    tail=slice(-protocol.stable_steps,None)
    on_target=np.linalg.norm(position[:,:2]-goal[:2],axis=-1)<=protocol.xy_tolerance_m
    supported=(gaps>=-protocol.penetration_tolerance_m)&(gaps<=protocol.support_gap_tolerance_m)
    withdrawn=(clearance>=protocol.tool_clearance_m)&(contacts.sum(-1)==0)&(np.abs(forces).sum(-1)<=1e-14)
    still=(np.linalg.norm(velocity,axis=-1)<=protocol.speed_tolerance_m_s)&(
        np.linalg.norm(angular,axis=-1)<=protocol.angular_speed_tolerance_rad_s)
    peak_lift=float((position[:,2]-source[2]).max())
    lifted=bool(peak_lift>=protocol.lift_threshold_m)
    final=position[tail]
    drift=float(np.linalg.norm(final-final[0],axis=-1).max())
    success=bool((on_target[tail]&supported[tail]&withdrawn[tail]&still[tail]).all()
        and drift<=protocol.max_window_drift_m and (lifted or not protocol.require_lift))
    return dict(success=success,complete=True,protocol=asdict(protocol),
        scope='isolated fixed-horizon endpoint diagnostics; no control decisions',
        metric_version=protocol.metric_version,peak_lift_m=peak_lift,
        stages=dict(lifted=lifted,
            reached_target=bool(on_target.any()),tool_withdrawn=bool(withdrawn.any()),
            stable_placement=success),final_xy_error_m=float(np.linalg.norm(position[-1,:2]-goal[:2])),
        final_support_gap_m=float(gaps[-1]),last_window_drift_m=drift,
        stable_window_seconds=protocol.stable_steps/protocol.control_hz,
        cube_half_side_m=float(cube_half_side_m))
