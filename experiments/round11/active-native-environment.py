"""Actual PhysX dynamics and RTX RGB; import only after AppLauncher starts.

Two dynamic spherical finger actors represent a reduced parallel gripper. Its
carrier is reconstructed from finger telemetry. External forces are bounded PD
servos plus declared gravity compensation. No state write occurs after reset.
"""
from pathlib import Path
import json
import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationContext
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.sensors import Camera, CameraCfg
from pxr import UsdGeom, UsdPhysics
from .config import SceneConfig, commanded_fingertips, finite_servo_forces, cohesive_pair_force


class DiagnosticHistory:
    """Truth-only history, updated once per physics tick and never in observations."""
    def __init__(self,cfg,initial_position):
        self.cfg=cfg;self.initial=np.asarray(initial_position).copy()
        self.lifted=False;self.max_lateral_travel=0.;self.max_airborne_travel=0.
        self.max_table_gap=float(self.initial[2]-cfg.radius_m)
        self.airborne_start=None;self.pickup_near_source=False
        self.airborne_ticks=0;self.max_airborne_ticks=0;self.segments=0

    def update(self,position):
        p=np.asarray(position);c=self.cfg;gap=float(p[2]-c.radius_m)
        self.max_table_gap=max(self.max_table_gap,gap)
        self.max_lateral_travel=max(self.max_lateral_travel,float(np.linalg.norm(p[:2]-self.initial[:2])))
        if gap>=10e-6:
            self.lifted=True
            if self.airborne_start is None:
                self.airborne_start=p.copy();self.segments+=1
                self.pickup_near_source=bool(np.linalg.norm(p[:2]-[c.source_x_m,0.])<=25e-6)
            self.airborne_ticks+=1;self.max_airborne_ticks=max(self.max_airborne_ticks,self.airborne_ticks)
            if self.pickup_near_source:
                self.max_airborne_travel=max(self.max_airborne_travel,float(np.linalg.norm(p[:2]-self.airborne_start[:2])))
        else:
            self.airborne_start=None;self.airborne_ticks=0;self.pickup_near_source=False


def camera_transform(eye, target):
    z=np.asarray(target)-eye; z=z/np.linalg.norm(z)
    x=np.cross(z,[0.,0.,1.]); x=x/np.linalg.norm(x)
    y=np.cross(z,x)
    T=np.eye(4); T[:3,:3]=np.stack([x,y,z],axis=1); T[:3,3]=eye
    return T


def matrix_quaternion(R):
    from scipy.spatial.transform import Rotation
    q=Rotation.from_matrix(R).as_quat()
    return np.array([q[3],q[0],q[1],q[2]])


def align_z_quaternion(vector):
    """Return a USD quaternion that points a cylinder's local z axis at vector."""
    z=np.asarray(vector,dtype=np.float64)
    norm=np.linalg.norm(z)
    if norm<1e-15:return np.array([1.,0.,0.,0.])
    z=z/norm
    reference=np.array([0.,0.,1.]) if abs(z[2])<.92 else np.array([0.,1.,0.])
    x=np.cross(reference,z);x/=max(np.linalg.norm(x),1e-15)
    y=np.cross(z,x)
    return matrix_quaternion(np.stack([x,y,z],axis=1))


class MicroPickPlaceEnv:
    def __init__(self,cfg=None,device='cuda:0'):
        self.cfg=(cfg or SceneConfig()).validate(); c=self.cfg
        self.u=1/c.length_unit_m; self.m=1/c.mass_unit_kg; self.f=self.u*self.m
        self.device=device; self.step_count=0; self.episode_id=0; self.recorder=None
        self.diagnostic_trace=None;self.diagnostic_trace_rows=0;self.diagnostic_trace_limit=0
        self.diagnostic_trace_interval=1;self.diagnostic_phase='unassigned'
        self.sim=SimulationContext(sim_utils.SimulationCfg(dt=c.dt,device=device,
            gravity=(0.,0.,-9.81*self.u),physx=sim_utils.PhysxCfg(enable_ccd=True),render_interval=c.physics_hz//c.control_hz))
        UsdGeom.SetStageMetersPerUnit(self.sim.stage,c.length_unit_m)
        self.sim.stage.SetMetadata('kilogramsPerUnit',c.mass_unit_kg)
        material=sim_utils.RigidBodyMaterialCfg(static_friction=c.friction,
            dynamic_friction=c.friction,restitution=c.restitution,
            friction_combine_mode='average',restitution_combine_mode='min')
        collision=sim_utils.CollisionPropertiesCfg(contact_offset=c.contact_offset_m*self.u,rest_offset=0.)
        table=sim_utils.CuboidCfg(size=(.6,.6,.04),collision_props=collision,physics_material=material,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.32,.32,.32),roughness=.9))
        table.func('/World/Table',table,translation=(0.,0.,-.02))
        self.table_markers=np.array([[-130e-6,-100e-6,0.],[130e-6,-100e-6,0.],[0.,130e-6,0.]])
        palette=[(.05,.1,.95),(.05,.9,.9),(.55,.05,.9)]
        for i,(pos,color) in enumerate(zip(self.table_markers,palette)):
            visual=sim_utils.CylinderCfg(radius=8e-6*self.u,height=.01e-6*self.u,visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color,roughness=.8))
            marker_pos=pos.copy();marker_pos[2]=.005e-6
            visual.func('/World/Marker'+str(i),visual,translation=tuple(marker_pos*self.u))
        for name,x,color in [('Source',c.source_x_m,(.9,.05,.4)),('Goal',c.target_x_m,(.1,1.,.1))]:
            visual=sim_utils.CylinderCfg(radius=35e-6*self.u,height=.15e-6*self.u,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color,roughness=.9))
            visual.func('/World/'+name,visual,translation=(x*self.u,0.,.1e-6*self.u))
        # Visual-only robot arm proxy. The contact solver still uses the two
        # dynamic fingertip actors below; this arm is deliberately non-colliding
        # so it cannot change contact outcomes or enter model observations.
        self.robot_arm_visual_paths=[];self.robot_arm_visual_ops={}
        arm_metal=sim_utils.PreviewSurfaceCfg(diffuse_color=(.42,.47,.54),metallic=.82,roughness=.24)
        arm_joint=sim_utils.PreviewSurfaceCfg(diffuse_color=(.055,.07,.09),metallic=.68,roughness=.3)
        arm_tool=sim_utils.PreviewSurfaceCfg(diffuse_color=(.12,.16,.2),metallic=.9,roughness=.2)
        visual_collision=sim_utils.CollisionPropertiesCfg(collision_enabled=False)
        arm_center=np.array([c.source_x_m,0.,c.radius_m])
        # Keep the shoulder and elbow fixed in world space, as in the Mini
        # scene.  Only the wrist/tool section follows the measured fingertip
        # carrier; this is a visual kinematic overlay, not an arm actuator.
        arm_points=[arm_center+np.array([220e-6,160e-6,15e-6]),
                    arm_center+np.array([175e-6,125e-6,75e-6]),
                    arm_center+np.array([105e-6,82e-6,145e-6]),
                    arm_center+np.array([42e-6,35e-6,85e-6]),arm_center.copy()]
        self.robot_arm_reference_center=arm_center
        self.robot_arm_reference_points=np.asarray(arm_points)
        self.robot_arm_link_specs=[]
        for index,(start,end) in enumerate(zip(arm_points[:-1],arm_points[1:])):
            path='/World/RobotArm/Link'+str(index)
            link=sim_utils.CylinderCfg(radius=(18e-6 if index<3 else 12e-6)*self.u,
                height=float(np.linalg.norm(end-start))*self.u,collision_props=visual_collision,visual_material=arm_metal)
            link.func(path,link,translation=tuple(((start+end)/2)*self.u),orientation=tuple(align_z_quaternion(end-start)))
            self.robot_arm_visual_paths.append(path);self.robot_arm_link_specs.append((path,index))
        for index,point in enumerate(arm_points[:-1]):
            path='/World/RobotArm/Joint'+str(index)
            joint=sim_utils.SphereCfg(radius=(25e-6 if index==0 else 20e-6)*self.u,collision_props=visual_collision,visual_material=arm_joint)
            joint.func(path,joint,translation=tuple(point*self.u))
            self.robot_arm_visual_paths.append(path)
        base_path='/World/RobotArm/Base'
        base=sim_utils.CylinderCfg(radius=42e-6*self.u,height=24e-6*self.u,collision_props=visual_collision,visual_material=arm_joint)
        base.func(base_path,base,translation=tuple(arm_points[0]*self.u))
        self.robot_arm_visual_paths.append(base_path)
        tool_path='/World/RobotArm/ToolPlate'
        tool=sim_utils.CuboidCfg(size=(65e-6*self.u,34e-6*self.u,12e-6*self.u),collision_props=visual_collision,visual_material=arm_tool)
        tool.func(tool_path,tool,translation=tuple(arm_points[-1]*self.u))
        self.robot_arm_visual_paths.append(tool_path)
        self.robot_arm_visual_metadata=dict(schema='visual-robot-arm-v1',model='Mini scaled Franka-inspired kinematic arm',
            collision_enabled=False,drives_fingertips=False,contact_dynamics='unchanged dynamic fingertip actors',
            follows='fixed shoulder/elbow; wrist and tool follow measured fingertip carrier for rendering only')
        for path in self.robot_arm_visual_paths:
            prim=self.sim.stage.GetPrimAtPath(path);xform=UsdGeom.Xformable(prim)
            xform.ClearXformOpOrder()
            self.robot_arm_visual_ops[path]=(xform.AddTranslateOp(),
                xform.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble))
        ball_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.16,.2,.27),metallic=.96,roughness=.17)
        rigid=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False,linear_damping=0.,angular_damping=0.,
            max_depenetration_velocity=c.max_depenetration_velocity_m_s*self.u,solver_position_iteration_count=16,solver_velocity_iteration_count=4,
            sleep_threshold=0.,stabilization_threshold=0.)
        self.bead=RigidObject(RigidObjectCfg(prim_path='/World/Bead',
            spawn=sim_utils.SphereCfg(radius=c.radius_m*self.u,rigid_props=rigid,
                mass_props=sim_utils.MassPropertiesCfg(mass=c.object_mass_kg*self.m),
                collision_props=collision,physics_material=material,
                visual_material=ball_material),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(c.source_x_m*self.u,0.,c.radius_m*self.u))))
        # Appearance-only surface speckles follow bead rigid transform; no colliders.
        for j,normal in enumerate([(0.,0.,1.),(.7,0.,.7),(-.5,.5,.7),(0.,-.8,.6),(.6,.6,.5),(-.7,-.2,.68),(.2,.75,.64),(-.25,-.7,.66)]):
            unit=np.asarray(normal)/np.linalg.norm(normal)
            spot=sim_utils.SphereCfg(radius=1.05e-6*self.u,collision_props=visual_collision,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.035,.055,.08),metallic=.9,roughness=.25))
            spot.func('/World/Bead/Speck'+str(j),spot,translation=tuple(unit*(c.radius_m-.2e-6)*self.u))
        self.fingers=[]
        for i in range(2):
            body=RigidObject(RigidObjectCfg(prim_path='/World/Finger'+str(i),
                spawn=sim_utils.SphereCfg(radius=c.fingertip_radius_m*self.u,rigid_props=rigid,
                    mass_props=sim_utils.MassPropertiesCfg(mass=c.fingertip_mass_kg*self.m),
                    collision_props=collision,physics_material=material,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.75,.75,.75),metallic=.2,roughness=.5)),
                init_state=RigidObjectCfg.InitialStateCfg(pos=((-.1 if i==0 else .1),0.,.08))))
            self.fingers.append(body)
        light=sim_utils.DomeLightCfg(intensity=1600.,color=(1.,1.,1.));light.func('/World/Light',light)
        self.cameras=[]
        for i in range(2):
            camera=Camera(CameraCfg(prim_path='/World/Camera'+str(i),width=c.image_size,height=c.image_size,
                update_period=0.,data_types=['rgb'],spawn=sim_utils.PinholeCameraCfg(
                    focal_length=12.,horizontal_aperture=8.,clipping_range=(.05,10.)),
                update_latest_camera_pose=False))
            self.cameras.append(camera)
        from pxr import PhysxSchema
        for path in ['/World/Bead','/World/Finger0','/World/Finger1']:
            PhysxSchema.PhysxRigidBodyAPI.Apply(self.sim.stage.GetPrimAtPath(path)).CreateEnableCCDAttr(True)
        self.sim.reset()
        for b in [self.bead]+self.fingers:b.update(c.dt)
        self.camera_K=None; self.last_servo_force=np.zeros((2,3)); self.last_external_bead=np.zeros(3)
        self.adhesion_enabled=True
        self.reset(0)

    def _state(self):
        bp=self.bead.data.root_pos_w[0].detach().cpu().numpy()/self.u
        bv=self.bead.data.root_lin_vel_w[0].detach().cpu().numpy()/self.u
        fp=np.stack([b.data.root_pos_w[0].detach().cpu().numpy()/self.u for b in self.fingers])
        fv=np.stack([b.data.root_lin_vel_w[0].detach().cpu().numpy()/self.u for b in self.fingers])
        return bp,bv,fp,fv

    def _write_reset_body(self,b,pos):
        state=torch.zeros((1,13),device=self.device);state[0,:3]=torch.as_tensor(pos*self.u,device=self.device);state[0,3]=1.
        b.write_root_state_to_sim(state);b.reset();b.update(self.cfg.dt)

    def reset(self,seed=0,object_position=None,gripper_position=None):
        c=self.cfg;rng=np.random.default_rng(seed)
        self.episode_id=int(seed);self.step_count=0;self.previous_action=np.zeros(5,dtype=np.float32)
        pos=np.array([c.source_x_m+rng.uniform(-5e-6,5e-6),rng.uniform(-5e-6,5e-6),c.radius_m+.2e-6]) if object_position is None else np.array(object_position)
        self.target_center=np.array([c.source_x_m,0.,80e-6]) if gripper_position is None else np.array(gripper_position)
        self.target_yaw=0.;self.target_aperture=100e-6
        targets=commanded_fingertips(self.target_center,self.target_yaw,self.target_aperture,c.fingertip_radius_m)
        self._write_reset_body(self.bead,pos)
        for b,p in zip(self.fingers,targets):self._write_reset_body(b,p)
        self.history=DiagnosticHistory(c,pos)
        self.physics_state_corrections=0
        self.max_penetration_m=0.;self.peak_servo_force_n=0.;self.physics_ticks=0
        self.last_servo_force=np.zeros((2,3));self.last_external_bead=np.zeros(3)
        self.last_force_components={};self.last_estimated_reaction=np.zeros(3)
        self.last_estimated_finger_reaction=np.zeros((2,3))
        self._reset_control_diagnostics(pos,np.zeros(3),targets,np.zeros((2,3)))
        self._render()
        return self.observation()

    def _reset_control_diagnostics(self,bp,bv,fp,fv):
        self.control_initial_bead_velocity=bv.copy();self.control_initial_finger_velocity=fv.copy()
        self.control_applied_bead_impulse=np.zeros(3);self.control_applied_finger_impulse=np.zeros((2,3))
        self.control_ticks=0;self.control_table_gap_min=float(bp[2]-self.cfg.radius_m)
        self.control_table_gap_max=self.control_table_gap_min
        self.control_bead_peak_speed=float(np.linalg.norm(bv))

    def begin_diagnostic_trace(self,path,sample_hz=100,max_rows=20000):
        if self.diagnostic_trace is not None:raise RuntimeError('Diagnostic trace already active')
        self.diagnostic_trace=Path(path).open('x',buffering=1)
        self.diagnostic_trace_rows=0;self.diagnostic_trace_limit=int(max_rows)
        self.diagnostic_trace_interval=max(1,round(self.cfg.physics_hz/sample_hz))

    def end_diagnostic_trace(self):
        if self.diagnostic_trace is not None:self.diagnostic_trace.close();self.diagnostic_trace=None
        return self.diagnostic_trace_rows

    def _physics_step(self):
        c=self.cfg;bp,bv,fp,fv=self._state()
        target=commanded_fingertips(self.target_center,self.target_yaw,self.target_aperture,c.fingertip_radius_m)
        servo=finite_servo_forces(fp,fv,target,c)
        # Declared gravity compensation is finite and included in force audit.
        servo[:,2]+=c.fingertip_mass_kg*9.81
        mag=np.linalg.norm(servo,axis=-1,keepdims=True)
        servo*=np.minimum(1.,c.servo_force_limit_n/np.maximum(mag,1e-30))
        drag_force=-6*np.pi*c.air_viscosity_pa_s*c.radius_m*bv
        bead_force=drag_force.copy();finger_cohesive=np.zeros((2,3))
        table_cohesive=np.zeros(3);finger_on_bead=np.zeros((2,3))
        bead_omega=self.bead.data.root_ang_vel_w[0].detach().cpu().numpy()
        bead_torque=-8*np.pi*c.air_viscosity_pa_s*c.radius_m**3*bead_omega
        if self.adhesion_enabled:
            table_cohesive=cohesive_pair_force(bp[2]-c.radius_m,np.array([0.,0.,1.]),c.table_adhesion_n,c.adhesion_range_m)
            bead_force+=table_cohesive
            for i in range(2):
                d=bp-fp[i];norm=np.linalg.norm(d);normal=d/max(norm,1e-15)
                force=cohesive_pair_force(norm-c.radius_m-c.fingertip_radius_m,normal,c.finger_adhesion_n,c.adhesion_range_m)
                bead_force+=force;finger_cohesive[i]-=force;finger_on_bead[i]=force
        self.last_servo_force=servo.copy();self.last_external_bead=bead_force.copy()
        bead_gravity=np.array([0.,0.,-c.object_mass_kg*9.81])
        finger_gravity=np.array([0.,0.,-c.fingertip_mass_kg*9.81])
        self.last_force_components=dict(bead_air_drag_n=drag_force.tolist(),
            bead_table_cohesion_n=table_cohesive.tolist(),bead_finger_cohesion_n=finger_on_bead.tolist(),
            bead_gravity_n=bead_gravity.tolist(),bead_applied_external_n=bead_force.tolist(),
            bead_air_drag_torque_nm=bead_torque.tolist(),finger_servo_including_gravity_compensation_n=servo.tolist(),
            finger_cohesion_n=finger_cohesive.tolist(),finger_gravity_n=finger_gravity.tolist())
        for b,force in zip([self.bead]+self.fingers,[bead_force,*(servo+finger_cohesive)]):
            ft=torch.as_tensor(force*self.f,device=self.device,dtype=torch.float32).reshape(1,1,3)
            torque=bead_torque if b is self.bead else np.zeros(3)
            tt=torch.as_tensor(torque*self.f*self.u,device=self.device,dtype=torch.float32).reshape(1,1,3)
            b.set_external_force_and_torque(ft,tt,is_global=True)
            b.write_data_to_sim()
        self.sim.step(render=False)
        for b in [self.bead]+self.fingers:b.update(c.dt)
        after_bp,after_bv,after_fp,after_fv=self._state()
        if not np.isfinite(after_bp).all():raise FloatingPointError('Nonfinite object state')
        pair_gaps=np.linalg.norm(after_fp-after_bp,axis=-1)-c.radius_m-c.fingertip_radius_m
        self.max_penetration_m=max(self.max_penetration_m,max(0.,-float(pair_gaps.min()),c.radius_m-float(after_bp[2])))
        self.peak_servo_force_n=max(self.peak_servo_force_n,float(np.linalg.norm(servo,axis=-1).max()))
        self.physics_ticks+=1
        self.history.update(after_bp)
        gap=float(after_bp[2]-c.radius_m)
        self.control_ticks+=1;self.control_table_gap_min=min(self.control_table_gap_min,gap)
        self.control_table_gap_max=max(self.control_table_gap_max,gap)
        self.control_bead_peak_speed=max(self.control_bead_peak_speed,float(np.linalg.norm(after_bv)))
        self.control_applied_bead_impulse+=(bead_force+bead_gravity)*c.dt
        self.control_applied_finger_impulse+=(servo+finger_cohesive+finger_gravity)*c.dt
        self.last_estimated_reaction=c.object_mass_kg*(after_bv-bv)/c.dt-bead_force-bead_gravity
        self.last_estimated_finger_reaction=c.fingertip_mass_kg*(after_fv-fv)/c.dt-servo-finger_cohesive-finger_gravity
        if self.diagnostic_trace is not None and self.physics_ticks%self.diagnostic_trace_interval==0:
            if self.diagnostic_trace_rows>=self.diagnostic_trace_limit:raise RuntimeError('Bounded diagnostic trace exhausted')
            record=self.diagnostics();record.update(phase=self.diagnostic_phase,sim_time_s=self.physics_ticks*c.dt)
            self.diagnostic_trace.write(json.dumps(record)+'\n');self.diagnostic_trace_rows+=1

    def _render(self):
        _,_,fp,fv=self._state();center=fp.mean(0)
        self._update_robot_arm_visual(center)
        axis=fp[1]-fp[0];yaw=np.arctan2(axis[1],axis[0])
        R=np.array([[np.cos(yaw),-np.sin(yaw),0.],[np.sin(yaw),np.cos(yaw),0.],[0.,0.,1.]])
        eye0=center+R@np.array([0.,-.45e-3,.5e-3])
        T0=camera_transform(eye0,center)
        T1=camera_transform(np.array([.4e-3,-.4e-3,.7e-3]),np.zeros(3))
        self.camera_transforms=np.stack([T0,T1]).astype(np.float32)
        for camera,T in zip(self.cameras,self.camera_transforms):
            pos=torch.as_tensor(T[None,:3,3]*self.u,device=self.device)
            q=torch.as_tensor(matrix_quaternion(T[:3,:3])[None],device=self.device,dtype=torch.float32)
            camera.set_world_poses(pos,q,convention='ros')
        self.sim.render()
        for camera in self.cameras:camera.update(0.,force_recompute=True)
        self.camera_K=np.stack([camera.data.intrinsic_matrices[0].cpu().numpy() for camera in self.cameras]).astype(np.float32)
        if self.recorder is not None:
            frames=np.stack([camera.data.output['rgb'][0,:,:,:3].cpu().numpy() for camera in self.cameras]).astype(np.uint8)
            self.recorder.capture(frames,episode_id=self.episode_id,step=self.step_count,physics_tick=self.physics_ticks,sim_time_s=self.physics_ticks*self.cfg.dt)

    def _update_robot_arm_visual(self,center):
        """Move the non-colliding arm visuals with the measured fingertip carrier."""
        from pxr import Gf
        def set_orientation(op,q):
            op.Set(Gf.Quatd(float(q[0]),Gf.Vec3d(float(q[1]),float(q[2]),float(q[3]))))
        delta=np.asarray(center)-self.robot_arm_reference_center
        # Preserve a fixed base and upper arm.  The final two points form a
        # small wrist/tool linkage that tracks the simulated finger carrier.
        points=self.robot_arm_reference_points.copy()
        points[3:]=self.robot_arm_reference_points[3:]+delta
        for path,index in self.robot_arm_link_specs:
            start,end=points[index],points[index+1]
            translate,orient=self.robot_arm_visual_ops[path]
            translate.Set(Gf.Vec3d(*(((start+end)/2)*self.u)));set_orientation(orient,align_z_quaternion(end-start))
        for index,point in enumerate(points[:-1]):
            translate,orient=self.robot_arm_visual_ops['/World/RobotArm/Joint'+str(index)]
            translate.Set(Gf.Vec3d(*(point*self.u)));set_orientation(orient,np.array([1.,0.,0.,0.]))
        translate,orient=self.robot_arm_visual_ops['/World/RobotArm/Base']
        translate.Set(Gf.Vec3d(*(points[0]*self.u)));set_orientation(orient,np.array([1.,0.,0.,0.]))
        translate,orient=self.robot_arm_visual_ops['/World/RobotArm/ToolPlate']
        translate.Set(Gf.Vec3d(*(points[-1]*self.u)));set_orientation(orient,np.array([1.,0.,0.,0.]))

    def observation(self):
        c=self.cfg;_,_,fp,fv=self._state();axis=fp[1]-fp[0];dist=np.linalg.norm(axis)
        direction=axis/max(dist,1e-15);aperture=dist-2*c.fingertip_radius_m
        rgb=np.stack([camera.data.output['rgb'][0,:,:,:3].cpu().numpy() for camera in self.cameras]).astype(np.uint8)
        return dict(schema_version='qawm-contact-v1',episode_id=self.episode_id,step=self.step_count,
            rgb=rgb,camera_K=self.camera_K.copy(),camera_world_from_camera=self.camera_transforms.copy(),
            robot_finger_positions=fp.astype(np.float32),robot_finger_velocities=fv.astype(np.float32),
            robot_finger_targets=commanded_fingertips(self.target_center,self.target_yaw,self.target_aperture,c.fingertip_radius_m).astype(np.float32),
            robot_finger_radius=np.array([c.fingertip_radius_m],np.float32),
            robot_ee_position=fp.mean(0).astype(np.float32),robot_ee_velocity=fv.mean(0).astype(np.float32),
            robot_yaw=np.array([np.arctan2(axis[1],axis[0])],np.float32),robot_aperture=np.array([aperture],np.float32),
            robot_aperture_velocity=np.array([np.dot(fv[1]-fv[0],direction)],np.float32),
            previous_action=self.previous_action.copy(),time_remaining=np.array([max(0.,(c.episode_steps-self.step_count)/c.episode_steps)],np.float32))

    def diagnostics(self):
        c=self.cfg;bp,bv,fp,fv=self._state()
        h=self.history
        clear=np.linalg.norm(fp-bp,axis=-1)-c.radius_m-c.fingertip_radius_m
        gap=bp[2]-c.radius_m
        success=bool(h.lifted and h.max_airborne_travel>=50e-6 and
            np.linalg.norm(bp[:2]-[c.target_x_m,0.])<=25e-6 and abs(gap)<=1e-6 and
            np.linalg.norm(bv)<=5e-6 and np.all(clear>=10e-6))
        duration=self.control_ticks*c.dt
        bead_reaction_impulse=c.object_mass_kg*(bv-self.control_initial_bead_velocity)-self.control_applied_bead_impulse
        finger_reaction_impulse=c.fingertip_mass_kg*(fv-self.control_initial_finger_velocity)-self.control_applied_finger_impulse
        return dict(episode_id=self.episode_id,step=self.step_count,object_position_m=bp.tolist(),object_radius_m=c.radius_m,table_normal=[0.,0.,1.],table_offset_m=0.,object_velocity_m_s=bv.tolist(),table_gap_m=float(gap),
            finger_gaps_m=clear.tolist(),servo_force_n=self.last_servo_force.tolist(),
            external_cohesive_bead_force_n=self.last_external_bead.tolist(),
            legacy_external_cohesive_field_note='Historical name includes air drag; use applied_force_components for separated terms',
            actual_finger_positions_m=fp.tolist(),actual_finger_velocities_m_s=fv.tolist(),
            actual_finger_center_m=fp.mean(0).tolist(),actual_finger_center_velocity_m_s=fv.mean(0).tolist(),
            commanded_finger_targets_m=commanded_fingertips(self.target_center,self.target_yaw,self.target_aperture,c.fingertip_radius_m).tolist(),
            commanded_carrier_position_m=self.target_center.tolist(),commanded_aperture_m=float(self.target_aperture),
            bead_angular_velocity_rad_s=self.bead.data.root_ang_vel_w[0].detach().cpu().numpy().tolist(),
            applied_force_components=self.last_force_components,
            estimated_reaction_scope='Aggregate contact plus numerical integration residual, inferred from momentum; NOT measured individual contact forces',
            last_tick_estimated_bead_reaction_n=self.last_estimated_reaction.tolist(),
            last_tick_estimated_finger_reaction_n=self.last_estimated_finger_reaction.tolist(),
            control_estimated_bead_reaction_impulse_ns=bead_reaction_impulse.tolist(),
            control_estimated_finger_reaction_impulse_ns=finger_reaction_impulse.tolist(),
            control_estimated_bead_mean_reaction_n=(bead_reaction_impulse/duration).tolist() if duration else [0.,0.,0.],
            control_applied_bead_impulse_ns=self.control_applied_bead_impulse.tolist(),
            control_interval_duration_s=duration,control_interval_physics_ticks=self.control_ticks,
            control_table_gap_min_m=self.control_table_gap_min,control_table_gap_max_m=self.control_table_gap_max,
            control_bead_peak_speed_m_s=self.control_bead_peak_speed,
            lifted=h.lifted,max_table_gap_m=h.max_table_gap,airborne_segments=h.segments,
            current_continuous_airborne_duration_s=h.airborne_ticks*c.dt,
            max_continuous_airborne_duration_s=h.max_airborne_ticks*c.dt,
            diagnostic_history_sampling='every physics tick',
            lateral_travel_m=h.max_lateral_travel,airborne_travel_m=h.max_airborne_travel,success=success,
            reward=float(success and self.step_count>=c.episode_steps),
            max_penetration_m=self.max_penetration_m,peak_servo_force_n=self.peak_servo_force_n,physics_ticks=self.physics_ticks,diagnostics_only=True)

    def step(self,action,render=True):
        action=np.asarray(action,dtype=np.float64)
        if action.shape!=(5,) or not np.isfinite(action).all() or np.any(np.abs(action)>1):raise ValueError('Action must be finite normalized 5D')
        c=self.cfg
        self._reset_control_diagnostics(*self._state())
        for _ in range(c.physics_hz//c.control_hz):
            delta=action[:3]*c.max_translation_speed_m_s*c.dt
            self.target_center+=delta
            self.target_center[:2]=np.clip(self.target_center[:2],-c.workspace_xy_m,c.workspace_xy_m)
            self.target_center[2]=np.clip(self.target_center[2],c.workspace_z_min_m,c.workspace_z_max_m)
            self.target_yaw+=action[3]*c.max_yaw_speed_rad_s*c.dt
            self.target_aperture=np.clip(self.target_aperture+action[4]*c.max_aperture_speed_m_s*c.dt,c.aperture_min_m,c.aperture_max_m)
            self._physics_step()
        self.previous_action=action.astype(np.float32);self.step_count+=1
        if render or self.recorder is not None:self._render()
        return self.observation(),self.diagnostics(),self.step_count>=c.episode_steps

    def close(self):
        self.end_diagnostic_trace()
        self.sim.clear_all_callbacks(); self.sim.clear_instance()
