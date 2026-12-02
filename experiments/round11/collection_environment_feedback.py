"""Trusted environment scalar feedback, never a policy observation interface.

Exact state may be used INSIDE a simulator reward function. Only the single
scalar returned here enters public training data. This module cannot choose,
replace, terminate, hold or recover a robot action. Original scalar recordings
remain preserved when this separately versioned target is derived offline.
"""
from dataclasses import dataclass,asdict
import math

@dataclass(frozen=True)
class RewardSpec:
    cube_side_m:float=50e-6
    lift_threshold_m:float=20e-6
    goal_tolerance_m:float=5e-6
    support_gap_tolerance_m:float=.5e-6
    penetration_tolerance_m:float=.1e-6
    tool_clearance_m:float=20e-6
    speed_tolerance_m_s:float=2e-6
    angular_speed_tolerance_rad_s:float=.05
    progress_weight:float=1.
    goal_weight:float=.1
    lift_progress_weight:float=.5
    released_placement_weight:float=2.
    failure_weight:float=1.
    action_weight:float=.01
    contract:str='task2-scalar-progress-lift-release-v1'

@dataclass(frozen=True)
class EnvironmentRewardState:
    object_position_m:tuple
    object_velocity_m_s:tuple
    object_angular_velocity_rad_s:tuple
    support_gap_m:float
    minimum_tool_surface_gap_m:float
    finger_contact_counts:tuple
    finger_adhesion_magnitudes_n:tuple
    physics_QA_passed:bool
    dropped:bool=False

def norm(x):return math.sqrt(sum(float(v)**2 for v in x))
def difference(a,b):return tuple(float(x)-float(y) for x,y in zip(a,b))

class ScalarRewardTracker:
    def __init__(self,*,source_position_m,goal_position_m,spec=RewardSpec()):
        self.source=tuple(source_position_m);self.goal=tuple(goal_position_m);self.spec=spec
        self.peak_height_m=self.source[2]

    def transition(self,previous,current,action):
        s=self.spec
        if len(action)!=5 or any(not math.isfinite(float(x)) or abs(x)>1 for x in action):raise ValueError('Invalid executed action')
        for state in (previous,current):
            values=state.object_position_m+state.object_velocity_m_s+state.object_angular_velocity_rad_s
            if not all(math.isfinite(float(x)) for x in values):raise ValueError('Nonfinite environment reward state')
        d0=norm(difference(previous.object_position_m,self.goal));d1=norm(difference(current.object_position_m,self.goal))
        progress=max(-1.,min(1.,(d0-d1)/s.cube_side_m))
        old_lift=max(0.,min(1.,(self.peak_height_m-self.source[2])/s.lift_threshold_m))
        self.peak_height_m=max(self.peak_height_m,current.object_position_m[2])
        new_lift=max(0.,min(1.,(self.peak_height_m-self.source[2])/s.lift_threshold_m))
        xy=norm(difference(current.object_position_m[:2],self.goal[:2]))
        placement=(new_lift>=1. and xy<=s.goal_tolerance_m
            and -s.penetration_tolerance_m<=current.support_gap_m<=s.support_gap_tolerance_m
            and current.minimum_tool_surface_gap_m>=s.tool_clearance_m
            and sum(current.finger_contact_counts)==0 and sum(map(abs,current.finger_adhesion_magnitudes_n))<=1e-14
            and norm(current.object_velocity_m_s)<=s.speed_tolerance_m_s
            and norm(current.object_angular_velocity_rad_s)<=s.angular_speed_tolerance_rad_s)
        failed=not current.physics_QA_passed or current.dropped
        value=(s.progress_weight*progress+s.goal_weight*math.exp(-d1/s.cube_side_m)
            +s.lift_progress_weight*(new_lift-old_lift)+s.released_placement_weight*float(placement)
            -s.failure_weight*float(failed)-s.action_weight*sum(float(x)**2 for x in action)/5)
        # The caller writes this scalar only; hidden components/state are not
        # model inputs or event supervision. No action is generated here.
        return float(value)
