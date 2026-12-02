"""Train-data visual servo teacher, never a QAWM model-evaluation policy.

Inputs are exactly public dual RGB, camera calibration, robot telemetry and
declared cube/support/tool geometry. No environment or simulator truth object
is accepted. Actual endpoint labels are computed separately after recording.
"""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
import cv2

def _saturated_gold_component(image):
    hsv=cv2.cvtColor(np.ascontiguousarray(image),cv2.COLOR_RGB2HSV)
    h,s,v=hsv.transpose(2,0,1)
    mask=(h>=10)&(h<=45)&(s>=145)&(v>=15)&(v<=230)
    labels,n=ndimage.label(mask)
    if not n:raise ValueError('Saturated gold object is not visible')
    sizes=np.bincount(labels.ravel());sizes[0]=0;mask=labels==sizes.argmax()
    yy,xx=np.nonzero(mask)
    if len(xx)<48:raise ValueError('Insufficient visible saturated gold pixels')
    points=np.c_[xx+.5,yy+.5];hull=ConvexHull(points)
    return dict(mask=mask,polygon=points[hull.vertices],center=points.mean(0),pixels=len(xx))
from rgb_pose_fit_reference import PoseFitConfig,_gold_component,_triangulate_centers,project_corners

@dataclass(frozen=True)
class Settings:
    cube_side_m:float=50e-6
    grip_reference_offset_m:float=30e-6
    open_aperture_m:float=150e-6
    close_aperture_m:float=40e-6
    lift_m:float=60e-6
    retreat_m:float=100e-6
    translation_speed_m_s:float=200e-6
    aperture_speed_m_s:float=200e-6
    yaw_speed_rad_s:float=.1
    control_s:float=.1
    approach_speed_m_s:float=100e-6
    contact_speed_m_s:float=40e-6
    minimum_command_clearance_m:float=50.500052e-6
    maximum_retries:int=3

def numpy_public(observation):
    raw=observation if isinstance(observation,dict) else observation.__dict__
    return {k:(v.detach().cpu().numpy() if hasattr(v,'detach') else np.asarray(v)) for k,v in raw.items()}

class RGBGeometry:
    def __init__(self,side):
        self.side=side;self.rotation=np.eye(3);self.position=None;self.goal=None
        self.last_command=None;self.missing=0
        self.cfg=PoseFitConfig(minimum_convexity=.65,minimum_pixels=48,maximum_aspect=3.5)
    def observe(self,o,carry=False,allow_support_plane_fallback=False):
        images=o['rgb'][0].transpose(0,2,3,1);K=o['intrinsic'][0];T=o['camera_to_world'][0]
        command=o['commanded_position_m'][0].astype(float)
        # Target marker is an image measurement on the known support plane.
        r,g,b=images[0].astype(float).transpose(2,0,1)
        mask=(g>r*1.25)&(b>r*1.25)&(g>70)&(b>70)&(np.abs(g-b)<100)
        labels,n=ndimage.label(mask);sizes=np.bincount(labels.ravel());sizes[0]=0
        if self.goal is None and n and sizes.max()>=12:
            yy,xx=np.nonzero(labels==sizes.argmax());pixel=np.c_[xx+.5,yy+.5,np.ones(len(xx))]
            rays=(T[0,:3,:3]@(np.linalg.inv(K[0])@pixel.T)).T
            plane=float(o['support_plane_z_m'][0,0])+.15e-6
            depth=(plane-T[0,2,3])/rays[:,2]
            pts=T[0,:3,3]+depth[:,None]*rays
            if (depth>0).all() and np.isfinite(pts).all():
                self.goal=np.r_[(pts[:,:2].min(0)+pts[:,:2].max(0))/2,plane-.15e-6+self.side/2]
        receipt={}
        try:
            components=[_saturated_gold_component(image) for image in images]
            initial,triangulation=_triangulate_centers(components,K,T,self.cfg)
            boxes=np.stack([np.r_[v['polygon'].min(0),v['polygon'].max(0)] for v in components])
            rotation0=Rotation.from_matrix(self.rotation).as_rotvec()
            def residual(x):
                position=initial+x[:3]*self.side;rot=Rotation.from_rotvec(x[3:]).as_matrix()
                px,depth=project_corners(position,rot,K,T,self.side)
                if depth.min()<=1e-7:return np.full(8,1e4)
                projected=np.concatenate((px.min(1),px.max(1)),1)
                return (projected-boxes).ravel()
            fit=least_squares(residual,np.r_[np.zeros(3),rotation0],max_nfev=35,ftol=1e-5,xtol=1e-5,gtol=1e-5,
                bounds=(np.r_[[ -2.]*3,[-np.pi]*3],np.r_[[2.]*3,[np.pi]*3]))
            position=initial+fit.x[:3]*self.side
            if not np.isfinite(position).all() or np.sqrt(np.mean(fit.fun**2))>6:
                raise ValueError('RGB box-fit residual unavailable')
            self.position=position;self.rotation=Rotation.from_rotvec(fit.x[3:]).as_matrix();self.missing=0
            receipt.update(measured=True,box_RMS_px=float(np.sqrt(np.mean(fit.fun**2))),triangulation=triangulation)
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:
            self.missing+=1;receipt.update(measured=False,reason=str(error),missing_frames=self.missing)
            fallback=False
            if allow_support_plane_fallback:
                try:
                    component=_saturated_gold_component(images[0])
                    pixel=np.r_[component['center'],1.]
                    ray=T[0,:3,:3]@np.linalg.solve(K[0],pixel)
                    plane=float(o['support_plane_z_m'][0,0])+self.side*.5
                    depth=(plane-T[0,2,3])/ray[2]
                    candidate=T[0,:3,3]+depth*ray
                    if depth>0 and np.isfinite(candidate).all():
                        self.position=candidate;self.missing=0;fallback=True
                        receipt.update(measured=True,source='fixed_RGB_gold_centroid_plus_declared_support_plane',
                            support_plane_assumption=True,valid_only_during_ungrasped_approach=True)
                except (ValueError,RuntimeError,np.linalg.LinAlgError):pass
            if not fallback:
                if self.position is None or self.missing>12:raise RuntimeError('RGB object unavailable:'+str(error)) from error
                # Explicit estimated carry state; never confirms visual lift.
                if carry and self.last_command is not None:self.position=self.position+command-self.last_command
        self.last_command=command.copy()
        if self.goal is None:raise RuntimeError('Target marker has not been observed in RGB')
        return self.position.copy(),self.goal.copy(),receipt

class CollectionTeacher:
    def __init__(self,settings=Settings()):self.cfg=settings;self.reset()
    def reset(self):
        self.geometry=RGBGeometry(self.cfg.cube_side_m);self.stage='approach_above';self.elapsed=0
        self.source=None;self.retries=0;self.last=None;self.history=[];self.reference_yaw=None
    def switch(self,name):self.stage=name;self.elapsed=0
    def act(self,observation):
        o=numpy_public(observation);c=self.cfg
        command=o['commanded_position_m'][0].astype(float);aperture=float(o['commanded_aperture_m'][0,0])
        carry=self.stage in ['lift','transport','lower']
        p,goal,visual=self.geometry.observe(o,carry=carry,allow_support_plane_fallback=self.stage in ['approach_above','descend'])
        if self.source is None:self.source=p.copy()
        if self.reference_yaw is None:self.reference_yaw=float(o['commanded_yaw_rad'][0,0])
        offset=np.array([0.,0.,c.grip_reference_offset_m]);above=self.source+offset+[0.,0.,c.lift_m]
        target=command.copy();opening=c.open_aperture_m;speed=c.approach_speed_m_s
        stage=self.stage;self.elapsed+=1
        if stage=='approach_above':
            target=above
            if np.linalg.norm(command-target)<3e-6 and abs(aperture-opening)<2e-6:self.switch('descend')
        elif stage=='descend':
            # The source estimate is refreshed from actual current RGB.
            self.source=.7*self.source+.3*p;target=self.source+offset;speed=c.contact_speed_m_s
            if np.linalg.norm(command-target)<2e-6:self.switch('close')
        elif stage=='close':
            target=self.source+offset;opening=c.close_aperture_m;speed=c.contact_speed_m_s
            actual=o['finger_joint_position_m'][0].astype(float)
            velocity=float(np.max(np.abs(o['finger_joint_velocity_m_s'][0])))
            # Both jaws must stall outside their requested targets. A sum
            # tracking error can be caused by just one loaded jaw.
            loaded=bool(np.all(actual>opening*.5+.25e-6) and velocity<2e-6)
            if self.elapsed>=8 and loaded:self.switch('lift')
            elif self.elapsed>=18:
                if self.retries<c.maximum_retries:
                    self.retries+=1;self.source=p.copy();self.switch('approach_above')
                else:self.switch('withdraw_failed')
        elif stage=='lift':
            target=above;opening=c.close_aperture_m;speed=40e-6
            if np.linalg.norm(command-target)<3e-6 and self.elapsed>=8:
                if visual.get('measured') is True and p[2]-self.source[2]>=20e-6:self.switch('transport')
                elif self.retries<c.maximum_retries:
                    self.retries+=1;self.source=p.copy();self.switch('approach_above')
                else:self.switch('withdraw_failed')
        elif stage=='transport':
            target=command.copy();target[:2]+=goal[:2]-p[:2]
            target[2]=self.source[2]+c.grip_reference_offset_m+c.lift_m;opening=c.close_aperture_m
            if np.linalg.norm(p[:2]-goal[:2])<2.5e-6:self.switch('lower')
        elif stage=='lower':
            target=command.copy();target[:2]+=goal[:2]-p[:2];target[2]=goal[2]+c.grip_reference_offset_m
            opening=c.close_aperture_m;speed=c.contact_speed_m_s
            if abs(command[2]-target[2])<2e-6 and np.linalg.norm(p[:2]-goal[:2])<3e-6:self.switch('release')
        elif stage=='release':
            target=np.r_[command[:2],goal[2]+c.grip_reference_offset_m];opening=c.open_aperture_m
            if self.elapsed>=12 and abs(aperture-opening)<2e-6:self.switch('withdraw')
        elif stage in ['withdraw','withdraw_failed','settle']:
            target=np.r_[command[:2],goal[2]+c.grip_reference_offset_m+c.retreat_m];opening=c.open_aperture_m
            if stage=='withdraw' and np.linalg.norm(command-target)<3e-6:self.switch('settle')
            if stage=='settle' and self.elapsed>=12:
                error=np.linalg.norm(p[:2]-goal[:2]);height=abs(p[2]-goal[2])
                if (error>4.5e-6 or height>5e-6) and self.retries<c.maximum_retries:
                    self.retries+=1;self.source=p.copy();self.switch('approach_above')
        else:raise RuntimeError('Undeclared collection stage')
        target[2]=max(target[2],float(o['support_plane_z_m'][0,0])+c.minimum_command_clearance_m)
        delta=target-command;displacement=np.clip(delta,-speed*c.control_s,speed*c.control_s)
        action=np.zeros(5,dtype=np.float32);action[:3]=displacement/(c.translation_speed_m_s*c.control_s)
        action[3]=np.clip((self.reference_yaw-float(o['commanded_yaw_rad'][0,0]))/(c.yaw_speed_rad_s*c.control_s),-1,1)
        action[4]=np.clip((opening-aperture)/(c.aperture_speed_m_s*c.control_s),-1,1)
        action=np.clip(action,-1,1)
        record=dict(wall_epoch=__import__('time').time(),actual_finger_positions_m=o['finger_joint_position_m'][0].tolist(),actual_finger_velocities_m_s=o['finger_joint_velocity_m_s'][0].tolist(),commanded_position_m=command.tolist(),role='RGB_visual_servo_training_collector',teacher_stage=stage,stage_control=self.elapsed,
            estimated_object_position_m=p.tolist(),RGB_goal_position_m=goal.tolist(),measurement=visual,
            source='PublicObservation only; no environment/diagnostic/contact/truth input',action=action.tolist(),
            retries=self.retries,learned_model_SR_claim=False)
        self.history.append(record);self.last=record
        return action,record
