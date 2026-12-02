"""Shared public-RGB/robot-state completion trigger; never a task controller."""
from dataclasses import dataclass,asdict
import time
import numpy as np
from public_rgb_geometry_v126 import RGBGeometry
from public_rgb_marker_v126 import reference as marker_reference
from public_robot_geometry_v126 import DeclaredNeedleCAD

PUBLIC_FIELDS=set('rgb intrinsic camera_to_world finger_tip_m hand_position_m hand_yaw_rad joint_position_rad joint_velocity_rad_s finger_joint_position_m finger_joint_velocity_m_s commanded_position_m commanded_yaw_rad commanded_aperture_m previous_action support_plane_z_m support_center_xy_m support_half_width_m tabletop_plane_z_m time_remaining'.split())


@dataclass(frozen=True)
class CompletionSettings:
    cube_side_m:float=50e-6
    xy_tolerance_m:float=10e-6
    public_support_tolerance_m:float=5e-6
    tool_clearance_m:float=20e-6
    observed_lift_m:float=20e-6
    confirmation_frames:int=2
    observation_controls:int=10
    control_hz:int=10
    maximum_controls:int=300


class PublicCompletionMonitor:
    def __init__(self,declared_CAD,settings=CompletionSettings()):
        if settings.observation_controls/settings.control_hz!=1. or settings.maximum_controls!=300:
            raise ValueError('Exactly1second observation and300control timeout required')
        self.settings=settings;self.cad=DeclaredNeedleCAD(declared_CAD)
        self.geometry=RGBGeometry(settings.cube_side_m)
        self.goal=None;self.peak_public_lift=0.;self.consecutive=0;self.records=[]

    @staticmethod
    def public_values(observation):
        raw=observation if isinstance(observation,dict) else observation.__dict__
        if set(raw)!=PUBLIC_FIELDS:
            raise ValueError('Completion monitor accepts only the public observation whitelist')
        return {k:v.detach().cpu().numpy() if hasattr(v,'detach') else np.asarray(v) for k,v in raw.items()}

    def clearance_lower_bound(self,position,o):
        rotations=self.cad.finger_rotations(o['joint_position_rad'][0],o['finger_joint_position_m'][0],float(o['hand_yaw_rad'][0,0]))
        radius=np.sqrt(3.)*self.settings.cube_side_m*.5
        values=[]
        for collider in self.cad.colliders:
            i=self.cad.bodies.index(collider['body_path'])
            local=rotations[i].T@(position-o['finger_tip_m'][0,i])+self.cad.datums[i]
            vertices=np.asarray(collider['local_vertices_m'])
            delta=np.maximum(np.maximum(vertices.min(0)-local,local-vertices.max(0)),0.)
            values.append(float(np.linalg.norm(delta)-radius))
        return min(values)

    def observe_public(self,observation,control):
        started=time.perf_counter();o=self.public_values(observation);p=self.settings
        record=dict(control=int(control),valid=False,eligible=False,trigger=False,
            input='Same-frame dualRGB, optical calibration, declared support/CAD and robot telemetry only',
            private_diagnostics_or_policy_prediction_used=False)
        try:
            images=o['rgb'][0].transpose(0,2,3,1)
            if self.goal is None:
                _,_,marker=marker_reference(images,o['intrinsic'][0],o['camera_to_world'][0],float(o['support_plane_z_m'][0,0]))
                if not marker.get('valid'):
                    raise ValueError('RGB target square not resolved')
                self.goal=np.r_[marker['centre_xy_m'],float(o['support_plane_z_m'][0,0])+p.cube_side_m*.5]
            # The geometry class supplies a visual measurement only. The
            # shared goal is separately fitted from RGB square edges above.
            self.geometry.goal=self.goal.copy()
            position,_,evidence=self.geometry.observe(o,carry=False,allow_support_plane_fallback=False)
            if evidence.get('measured') is not True:
                raise ValueError('Fresh dual-view object measurement required')
            extent=float(np.abs(self.geometry.rotation[2]).sum()*p.cube_side_m*.5)
            bottom=float(position[2]-float(o['support_plane_z_m'][0,0])-extent)
            self.peak_public_lift=max(self.peak_public_lift,bottom)
            xy=float(np.linalg.norm(position[:2]-self.goal[:2]))
            clearance=self.clearance_lower_bound(position,o)
            eligible=bool(xy<=p.xy_tolerance_m and abs(bottom)<=p.public_support_tolerance_m
                and clearance>=p.tool_clearance_m and self.peak_public_lift>=p.observed_lift_m)
            self.consecutive=self.consecutive+1 if eligible else 0
            record.update(valid=True,eligible=eligible,trigger=self.consecutive>=p.confirmation_frames,
                estimated_object_position_m=position.tolist(),RGB_target_position_m=self.goal.tolist(),
                estimated_xy_error_m=xy,estimated_bottom_gap_m=bottom,
                conservative_tool_clearance_m=clearance,peak_observed_public_lift_m=self.peak_public_lift,
                consecutive_public_confirmations=self.consecutive,RGB_fit=evidence)
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:
            self.consecutive=0;record.update(reason=str(error),consecutive_public_confirmations=0)
        record['monitor_ms']=(time.perf_counter()-started)*1000.
        self.records.append(record)
        return record

    def disclosure(self):
        return dict(settings=asdict(self.settings),CAD_sha256=self.cad.sha256,
            role='Shared protocol monitor; no alignment/grasp/transport/release actions',
            support_gate_is_visual_measurement_tolerance_not_final_scoring_threshold=True,
            tool_clearance_is_lower_bound_from_declared_tool_boxes_and_cube_enclosing_sphere=True,
            final_success_scored_independently_after_fixed_observation=True)
