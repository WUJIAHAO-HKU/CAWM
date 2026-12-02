"""Native Mini articulation scene review, loaded only after Isaac AppLauncher.

Original robot, two attached needles and table USDs are referenced unchanged.
The original ideal-reference arm servo is disclosed; fingers and free ball are
never welded or state-corrected after reset. This is not a learning adapter.
"""
from copy import deepcopy
from pathlib import Path
import hashlib
import importlib.util
import json
import numpy as np
import torch
import isaaclab.sim as sim
from isaaclab.assets import Articulation,RigidObject,RigidObjectCfg
from isaaclab.sensors import Camera,CameraCfg
from isaaclab_tasks.direct.automate.assembly_env_cfg import AssemblyEnvCfg
from pxr import Usd,UsdGeom,Gf,UsdPhysics,PhysxSchema,UsdShade,UsdLux
from .arm_config import ArmSceneConfig
from .metal_material import apply_brushed_metal,make_studio_environment
from .persistent_surface import SurfaceBond, rotation as bond_rotation
from .adhesion import finite_adhesion_force,pair_adhesion_wrenches,oriented_box_surface_gap
from .physx_com import contact_point_samples,local_com_position

def subdivided_box_surface(lo,hi,divisions=16):
    """Closed outward-wound triangle surface with exactly the supplied bounds."""
    lo=np.asarray(lo,dtype=float);hi=np.asarray(hi,dtype=float)
    points=[];triangles=[];lookup={}
    def index(point):
        key=tuple(point)
        if key not in lookup:lookup[key]=len(points);points.append(point)
        return lookup[key]
    for axis in range(3):
        a=(axis+1)%3;b=(axis+2)%3
        for side in (0,1):
            for i in range(divisions):
                for j in range(divisions):
                    ids=[]
                    for u,v in ((i,j),(i+1,j),(i+1,j+1),(i,j+1)):
                        q=lo.copy();q[axis]=(lo if side==0 else hi)[axis]
                        q[a]=lo[a]+(hi[a]-lo[a])*u/divisions;q[b]=lo[b]+(hi[b]-lo[b])*v/divisions
                        ids.append(index(q.tolist()))
                    faces=((ids[0],ids[1],ids[2]),(ids[0],ids[2],ids[3]))
                    triangles.extend(faces if side else [tuple(reversed(f)) for f in faces])
    return points,triangles


def bounded_action(position,target,aperture,target_aperture,yaw,target_yaw,cfg):
    dp=np.zeros(3) if target is None else np.asarray(target,dtype=float)-position
    da=0. if target_aperture is None else float(target_aperture)-aperture
    dy=0. if target_yaw is None else float(target_yaw)-yaw
    return np.r_[np.clip(dp*cfg.control_hz/cfg.max_translation_speed_m_s,-1,1),
                 np.clip(dy*cfg.control_hz/cfg.max_yaw_speed_rad_s,-1,1),
                 np.clip(da*cfg.control_hz/cfg.max_aperture_speed_m_s,-1,1)]


def quaternion_down(yaw):
    return np.array([0.,np.cos(yaw/2),np.sin(yaw/2),0.])


def rotate(q,v):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(np.roll(np.asarray(q),-1)).apply(v)


def mesh_vertical_top(vertices,indices,counts,xy):
    """Exact triangle-ray intersections for static table geometry calibration."""
    hits=[];start=0;xy=np.asarray(xy)
    for count in counts:
        face=vertices[indices[start:start+count]];start+=count
        if not np.all((face[:,:2].min(0)<=xy)&(xy<=face[:,:2].max(0))):continue
        for i in range(1,len(face)-1):
            triangle=face[[0,i,i+1]]
            matrix=np.stack([triangle[1,:2]-triangle[0,:2],triangle[2,:2]-triangle[0,:2]],axis=1)
            if abs(np.linalg.det(matrix))<1e-14:continue
            weights=np.linalg.solve(matrix,xy-triangle[0,:2])
            if weights.min()>=-1e-9 and weights.sum()<=1+1e-9:
                hits.append(float(triangle[0,2]+weights@(triangle[1:,2]-triangle[0,2])))
    if not hits:raise ValueError('Declared ball location is outside the original table visual surface')
    return max(hits)


def align_table_collision(stage,source_xy,target_xy,units_per_m):
    """New scene instance override only; same table mesh and collision geometry."""
    visual=stage.GetPrimAtPath('/World/Table/Visuals/TableGeom')
    collider=stage.GetPrimAtPath('/World/Table/Collisions/Cube')
    mesh=UsdGeom.Mesh(visual);cache=UsdGeom.XformCache();transform=cache.GetLocalToWorldTransform(visual)
    points=np.array([transform.Transform(Gf.Vec3d(*map(float,v))) for v in mesh.GetPointsAttr().Get()])
    indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get());counts=mesh.GetFaceVertexCountsAttr().Get()
    tops=[mesh_vertical_top(points,indices,counts,np.asarray(xy)*units_per_m) for xy in [source_xy,target_xy]]
    box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'])
    before=float(box.ComputeWorldBound(collider).ComputeAlignedRange().GetMax()[2]);after=max(tops)
    delta=after-before;parent=cache.GetLocalToWorldTransform(collider.GetParent())
    local_delta=parent.GetInverse().TransformDir(Gf.Vec3d(0.,0.,delta))
    attribute=collider.GetAttribute('xformOp:translate');translation=attribute.Get()
    attribute.Set(translation+local_delta)
    return dict(scope='Instance-only translation of original table Cube collider; source assets, visible mesh and collider dimensions unchanged',
        original_collision_top_m=before/units_per_m,aligned_collision_top_m=after/units_per_m,
        visual_top_source_m=tops[0]/units_per_m,visual_top_target_m=tops[1]/units_per_m,
        collider_translation_delta_world_m=[0.,0.,delta/units_per_m],
        table_visual_slope_tolerance_m=abs(tops[1]-tops[0])/units_per_m)



# Preview-only calibrated mounts: these are fixed in the observed hand frame.
WRIST_PREVIEW_PROFILES={'wrist':dict(eye_xy_m=(375e-6,0.),look_xy_m=(75e-6,0.),eye_tip_offset_z_m=-1.2e-3,look_tip_offset_z_m=25e-6,aperture_mm=4.8)}

def preview_hand_mount(profile,tip):
    eye=np.r_[profile['eye_xy_m'],tip+profile['eye_tip_offset_z_m']]
    target=np.r_[profile['look_xy_m'],tip+profile['look_tip_offset_z_m']]
    z=(target-eye);z=z/np.linalg.norm(z)
    x=np.array([1.,0.,0.]);x=x-z*np.dot(x,z);x=x/np.linalg.norm(x)
    y=np.cross(z,x)
    return eye,target,np.stack((x,y,z),axis=1)

class ArmBallEnv:
    def __init__(self,cfg=None,device='cuda:0'):
        self.cfg=(cfg or ArmSceneConfig()).validate();c=self.cfg
        self.root=Path(c.project_root);self.mini=self.root/'Mini';self.device=device
        self.u=1/c.physics_length_unit_m;self.m=1/c.physics_mass_unit_kg
        self.force_units=self.u*self.m;self.torque_units=self.u*self.u*self.m
        self.physics_ticks=0;self.step_count=0;self.episode_id=0;self.phase='initialization'
        self.manifest=json.loads((self.mini/'assets/manifest.json').read_text())
        if abs(self.manifest['robot_scale']-c.robot_scale)>1e-12 or abs(self.manifest['table_scale']-c.table_scale)>1e-12:
            raise ValueError('Use the existing robot/table scales; rebuilding user assets is forbidden')
        self.robot_path=self.mini/'assets/runtime/franka_mini.usd';self.table_path=self.mini/'assets/runtime/table/table.usd'
        spec=importlib.util.spec_from_file_location('native_mini_kinematics',self.mini/'kinematics.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.kinematics=module.NeedleKinematics(self.robot_path,self.u)
        seed_pose,_=self.kinematics.forward(np.array([0.,-.785,0.,-2.356,0.,1.571,.785]))
        source_xy=seed_pose[:2,3] if c.source_position_m is None else np.asarray(c.source_position_m)[:2]
        self.asset_hashes={str(p.relative_to(self.root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [self.robot_path,self.table_path,self.mini/'kinematics.py']}
        original=deepcopy(AssemblyEnvCfg());sim_cfg=deepcopy(original.sim)
        sim_cfg.dt=c.dt;sim_cfg.device=device;sim_cfg.gravity=(0.,0.,-9.81*self.u)
        sim_cfg.render_interval=c.physics_hz//c.control_hz
        sim_cfg.physx.max_velocity_iteration_count=c.solver_velocity_iterations
        sim_cfg.physx.friction_offset_threshold=(.5e-6)*self.u*5
        sim_cfg.physx.friction_correlation_distance=(.5e-6)*self.u*5
        sim_cfg.physx.bounce_threshold_velocity=.001*self.u
        sim_cfg.physx.solve_articulation_contact_last=True
        self.sim=sim.SimulationContext(sim_cfg)
        UsdGeom.SetStageMetersPerUnit(self.sim.stage,c.physics_length_unit_m)
        self.sim.stage.SetMetadata('kilogramsPerUnit',c.physics_mass_unit_kg)
        table=sim.UsdFileCfg(usd_path=str(self.table_path))
        table.func('/World/Table',table,translation=(.55*c.table_scale*self.u,0.,0.),orientation=(.70710678,0.,0.,.70710678))
        self.table_alignment=align_table_collision(self.sim.stage,source_xy,source_xy+np.asarray(c.target_offset_m)[:2],self.u)
        # Preserve the original collider mesh and cached hull. The old table's
        # 10 um speculative margin is 40% of the review ball radius; author
        # the declared 0.1 um contact margin on this instance, matching ball.
        table_instance=self.sim.stage.GetPrimAtPath('/World/Table/Collisions/Cube')
        table_offset=table_instance.GetAttribute('physxCollision:contactOffset')
        self.table_contact_settings=dict(original_contact_offset_m=float(table_offset.Get())/self.u,
            instance_contact_offset_m=c.contact_offset_m,rest_offset_m=0.,
            original_cached_convex_hull_preserved=True,source_asset_modified=False)
        table_offset.Set(c.contact_offset_m*self.u)
        table_instance.GetAttribute('physxCollision:restOffset').Set(0.)
        self.table_contact_path='/World/Table/Collisions/Cube'
        original_material,_=UsdShade.MaterialBindingAPI(table_instance).ComputeBoundMaterial(materialPurpose='physics')
        self.table_contact_settings['physics_material_path']=str(original_material.GetPath()) if original_material else None
        if c.table_collision_mode in ('analytic-box','triangle-mesh'):
            # Equivalent physical box under the unchanged original table visual.
            bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy']).ComputeWorldBound(table_instance).ComputeAlignedRange()
            lo=np.asarray(bounds.GetMin());hi=np.asarray(bounds.GetMax())
            UsdPhysics.CollisionAPI(table_instance).GetCollisionEnabledAttr().Set(False)
            self.table_contact_path='/World/TableAnalyticCollision' if c.table_collision_mode=='analytic-box' else '/World/TableTriangleCollision'
            if c.table_collision_mode=='analytic-box':
                cube=UsdGeom.Cube.Define(self.sim.stage,self.table_contact_path);cube.CreateSizeAttr(2.)
                cube.AddTranslateOp().Set(Gf.Vec3d(*map(float,(hi+lo)/2)))
                cube.AddScaleOp().Set(Gf.Vec3d(*map(float,(hi-lo)/2)))
            else:
                center=(hi+lo)/2;vertices,faces=subdivided_box_surface(lo-center,hi-center)
                cube=UsdGeom.Mesh.Define(self.sim.stage,self.table_contact_path)
                cube.CreatePointsAttr(vertices);cube.CreateFaceVertexCountsAttr([3]*len(faces))
                cube.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
                cube.CreateSubdivisionSchemeAttr('none');cube.CreateOrientationAttr('rightHanded')
                cube.AddTranslateOp().Set(Gf.Vec3d(*map(float,center)))
                UsdPhysics.MeshCollisionAPI.Apply(cube.GetPrim()).CreateApproximationAttr('none')
                self.table_contact_settings.update(triangle_count=len(faces),vertex_count=len(vertices))
            cube.CreateVisibilityAttr().Set('invisible')
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
            cp=PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
            cp.CreateContactOffsetAttr(c.contact_offset_m*self.u);cp.CreateRestOffsetAttr(0.)
            material,_=UsdShade.MaterialBindingAPI(table_instance).ComputeBoundMaterial(materialPurpose='physics')
            if material:UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material,materialPurpose='physics')
            self.table_contact_settings.update(representation=c.table_collision_mode+' matching original world bounds',
                original_collision_disabled_in_instance=True,box_min_m=(lo/self.u).tolist(),box_max_m=(hi/self.u).tolist())
        else:self.table_contact_settings['representation']='original cached convex hull'
        table_stage=Usd.Stage.Open(str(self.table_path));table_collider=table_stage.GetPrimAtPath('/DemoTable/Collisions/Cube')
        box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy']).ComputeWorldBound(table_collider).ComputeAlignedRange()
        self.tabletop_z_m=self.table_alignment['aligned_collision_top_m']
        self.support_top_z_m=self.tabletop_z_m;self.support_manifest=None
        self.support_contact_path=self.table_contact_path
        if c.support_cube_size_m:
            size=c.support_cube_size_m
            center=np.r_[source_xy+np.asarray(c.target_offset_m)[:2]/2,self.tabletop_z_m+size/2]
            support=sim.CuboidCfg(size=(size*self.u,)*3,
                collision_props=sim.CollisionPropertiesCfg(contact_offset=c.contact_offset_m*self.u,rest_offset=0.),
                physics_material=sim.RigidBodyMaterialCfg(static_friction=c.ball_friction,dynamic_friction=c.ball_friction,restitution=0.),
                visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.18,.23,.29),metallic=.55,roughness=.38))
            self.support_contact_path='/World/FixedSupportCube'
            support.func(self.support_contact_path,support,translation=tuple(center*self.u))
            if self.sim.stage.GetPrimAtPath(self.support_contact_path).HasAPI(UsdPhysics.RigidBodyAPI):
                raise RuntimeError('Support must be static')
            self.support_root_path=self.support_contact_path
            self.support_contact_path+='/geometry/mesh'
            if not self.sim.stage.GetPrimAtPath(self.support_contact_path).HasAPI(UsdPhysics.CollisionAPI):
                raise RuntimeError('Support collider missing')
            self.support_top_z_m=self.tabletop_z_m+size
            self.support_manifest=dict(shape='cube',size_m=size,center_m=center.tolist(),top_z_m=self.support_top_z_m,
                fixed=True,rigid_body_api=False,collision_path=self.support_contact_path)
            self.support_manifest['material']=apply_brushed_metal(self.sim.stage,self.support_root_path,size*self.u/2,
                self.root/'Mini/new_data/contact_physics_v1/appearance/machined-steel-v4',shape='cube',finish='brushed')
        robot_cfg=deepcopy(original.robot);robot_cfg.prim_path='/World/Robot';robot_cfg.spawn.usd_path=str(self.robot_path)
        robot_cfg.spawn.collision_props=None;robot_cfg.spawn.activate_contact_sensors=False
        robot_cfg.spawn.rigid_props.max_depenetration_velocity=c.max_depenetration_velocity_m_s*self.u
        robot_cfg.spawn.rigid_props.solver_velocity_iteration_count=c.solver_velocity_iterations
        robot_cfg.spawn.articulation_props.solver_velocity_iteration_count=c.solver_velocity_iterations
        robot_cfg.spawn.rigid_props.sleep_threshold=0.;robot_cfg.spawn.rigid_props.stabilization_threshold=0.
        # Original Mini robot configuration disables arm/finger gravity; retain it.
        self.robot_gravity_disabled=bool(robot_cfg.spawn.rigid_props.disable_gravity)
        for name,actuator in robot_cfg.actuators.items():
            if name=='panda_hand':
                actuator.stiffness=c.finger_joint_stiffness_n_m*self.m
                actuator.damping=c.finger_joint_damping_n_s_m*self.m
                actuator.effort_limit=c.grip_force_limit_n*self.force_units
                actuator.effort_limit_sim=actuator.effort_limit
                actuator.velocity_limit=None;actuator.velocity_limit_sim=50e-6*self.u
                actuator.friction=0.
            else:
                actuator.effort_limit*=c.robot_scale**5*self.torque_units
                actuator.effort_limit_sim=actuator.effort_limit
                actuator.stiffness=c.arm_joint_stiffness_nm_rad*self.torque_units
                actuator.damping=c.arm_joint_damping_nm_s_rad*self.torque_units
        robot_cfg.init_state.pos=(0.,0.,0.);robot_cfg.init_state.rot=(1.,0.,0.,0.)
        robot_cfg.init_state.joint_pos={f'panda_joint{i+1}':v for i,v in enumerate([0.,-.785,0.,-2.356,0.,1.571,.785])}
        robot_cfg.init_state.joint_pos.update(panda_finger_joint1=.2,panda_finger_joint2=.2)
        self.robot=Articulation(robot_cfg)
        self.needle_collision_audit=[]
        for prim in self.sim.stage.Traverse():
            if str(prim.GetPath()).startswith('/World/Robot/') and prim.GetName() in ('MiniNeedle','MiniNeedleTip'):
                sdf=PhysxSchema.PhysxSDFMeshCollisionAPI(prim) if prim.GetName()=='MiniNeedleTip' else None
                if prim.GetName()=='MiniNeedleTip':
                    if not sdf:raise RuntimeError('Original needle must have native SDF collision')
                    previous=sdf.GetSdfResolutionAttr().Get();sdf.GetSdfResolutionAttr().Set(c.needle_sdf_resolution)
                else:previous=None
                collider=PhysxSchema.PhysxCollisionAPI.Apply(prim)
                collider.GetContactOffsetAttr().Set(c.contact_offset_m*self.u)
                collider.GetRestOffsetAttr().Set(0.)
                self.needle_collision_audit.append(dict(path=str(prim.GetPath()),original_sdf_resolution=previous,
                    resolution=sdf.GetSdfResolutionAttr().Get() if sdf else None,contact_offset_m=c.contact_offset_m,
                    rest_offset_m=0.,source_asset_modified=False))
        if len(self.needle_collision_audit)!=4 or sum(x['original_sdf_resolution'] is not None for x in self.needle_collision_audit)!=2:
            raise RuntimeError('Expected four needle mesh colliders and two original needle SDFs')
        self.finger_cfm_audit=[]
        for name in ('panda_leftfinger','panda_rightfinger'):
            prim=self.sim.stage.GetPrimAtPath('/World/Robot/'+name)
            api=PhysxSchema.PhysxRigidBodyAPI(prim)
            attr=api.GetCfmScaleAttr();before=attr.Get()
            if c.finger_cfm_scale is not None:attr.Set(c.finger_cfm_scale)
            self.finger_cfm_audit.append(dict(path=str(prim.GetPath()),original_cfm_scale=before,effective_cfm_scale=attr.Get()))
        material=sim.RigidBodyMaterialCfg(static_friction=c.ball_friction,dynamic_friction=c.ball_friction,restitution=c.ball_restitution)
        # SimulationContext.reset performs an internal physics step. Spawn at
        # the declared reset pose so that contact anchors are not created at a
        # different table location/gap before the first recorded physics tick.
        initial_source=np.array([source_xy[0],source_xy[1],self.support_top_z_m+c.ball_radius_m+c.initial_ball_gap_m])
        if c.source_position_m is not None:initial_source=np.asarray(c.source_position_m,dtype=float)
        shape_cfg=sim.CuboidCfg if c.object_shape=='cube' else sim.SphereCfg
        shape_args=dict(size=(2*c.ball_radius_m*self.u,)*3) if c.object_shape=='cube' else dict(radius=c.ball_radius_m*self.u)
        ball_spawn=shape_cfg(**shape_args,activate_contact_sensors=True,
            rigid_props=sim.RigidBodyPropertiesCfg(disable_gravity=False,linear_damping=0.,angular_damping=0.,
                max_depenetration_velocity=c.max_depenetration_velocity_m_s*self.u,solver_position_iteration_count=32,
                solver_velocity_iteration_count=c.solver_velocity_iterations,sleep_threshold=0.,stabilization_threshold=0.),
            collision_props=sim.CollisionPropertiesCfg(contact_offset=c.contact_offset_m*self.u,rest_offset=0.),
            mass_props=sim.MassPropertiesCfg(mass=c.ball_mass_kg*self.m),physics_material=material,
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.55,.57,.6),metallic=c.ball_metallic,roughness=c.ball_roughness))
        self.object_prim_path='/World/Cube' if c.object_shape=='cube' else '/World/Ball'
        self.ball=RigidObject(RigidObjectCfg(prim_path=self.object_prim_path,spawn=ball_spawn,
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(initial_source*self.u))))
        self.material_manifest=apply_brushed_metal(self.sim.stage,self.object_prim_path,c.ball_radius_m*self.u,
            self.root/'Mini/new_data/contact_physics_v1/appearance/machined-steel-v4',shape=c.object_shape,finish='gold-pvd')
        self.studio_environment=make_studio_environment(self.root/'Mini/new_data/contact_physics_v1/appearance/machined-steel-v3')
        dome=sim.DomeLightCfg(intensity=1200.,color=(.9,.93,1.),texture_file=str(self.studio_environment),texture_format='latlong')
        dome.func('/World/DomeLight',dome)
        key=sim.DistantLightCfg(intensity=1200.,color=(1.,.95,.88),angle=.4)
        key.func('/World/KeyLight',key,orientation=(.9238795,.3826834,0.,0.))
        # Broad fixed side fill makes vertical steel faces readable at this
        # microscope scale; no object-following lighting or physics changes.
        for name,direction,color in [('Front',(0.,1.,-.35),(1.,.96,.90)),('Right',(-1.,0.,-.4),(.88,.94,1.))]:
            fill=sim.DistantLightCfg(intensity=850.,color=color,angle=18.)
            d=Gf.Vec3d(*direction);d.Normalize()
            q=Gf.Rotation(Gf.Vec3d(0.,0.,-1.),d).GetQuat()
            fill.func('/World/SteelFill'+name,fill,orientation=(q.GetReal(),*q.GetImaginary()))
        # Fixed studio softboxes create readable steel reflections on flat
        # faces. Placement is from declared reset calibration, never tracked.
        self.studio_lights=[]
        for name,offset,width,height,intensity in [
            ('Front',(.0002,-.0015,.0008),.0014,.00055,1800.),
            ('Side',(.0013,.0004,.0006),.0005,.0012,1400.),
            ('Rim',(-.001,.0004,.0011),.0009,.00035,1600.)]:
            position=initial_source+np.asarray(offset)
            light=UsdLux.RectLight.Define(self.sim.stage,'/World/SteelSoftbox'+name)
            light.CreateWidthAttr(width*self.u);light.CreateHeightAttr(height*self.u)
            light.CreateIntensityAttr(intensity);light.CreateColorAttr(Gf.Vec3f(.97,.98,1.))
            light.AddTranslateOp().Set(Gf.Vec3d(*map(float,position*self.u)))
            direction=Gf.Vec3d(*map(float,initial_source-position));direction.Normalize()
            light.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0.,0.,-1.),direction).GetQuat()))
            self.studio_lights.append(dict(name=name,position_m=position.tolist(),width_m=width,height_m=height,intensity=intensity))
        self.cameras={}
        for name in ['fixed_detail','wrist']:
            # The wrist mount and look direction stay fixed in the measured
            # hand frame. Wider optics cover the declared 300 um approach;
            # neither ball pose nor outcome drives camera framing.
            aperture=20.955 if name=='overview' else (max(5.5,min(12.,c.ball_radius_m/25e-6*2.5)) if name=='fixed_detail' else max(7.5,min(12.,c.ball_radius_m/25e-6*2.5)))
            if name=='fixed_detail' and c.support_cube_size_m:aperture=max(7.5,14.*c.support_cube_size_m/1e-3)
            if name in WRIST_PREVIEW_PROFILES:aperture=WRIST_PREVIEW_PROFILES[name]['aperture_mm']
            camera=Camera(CameraCfg(prim_path='/World/ReviewCamera_'+name,width=c.image_size,height=c.image_size,
                update_period=0.,update_latest_camera_pose=True,data_types=['rgb'],spawn=sim.PinholeCameraCfg(focal_length=24.,horizontal_aperture=aperture,
                clipping_range=(.01 if name!='overview' else .1,500.))))
            self.cameras[name]=camera
        import carb
        carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
        self.sim.reset();self.robot.update(c.dt);self.ball.update(c.dt)
        from isaacsim.core.simulation_manager import SimulationManager
        self.ball_table_contacts=SimulationManager.get_physics_sim_view().create_rigid_contact_view(
            self.object_prim_path,filter_patterns=[self.support_contact_path],max_contact_data_count=64)
        self.contact_view_metadata=dict(sensor_count=self.ball_table_contacts.sensor_count,
            filter_count=self.ball_table_contacts.filter_count,
            sensor_paths=self.ball_table_contacts.sensor_paths,filter_paths=self.ball_table_contacts.filter_paths)
        if self.contact_view_metadata['sensor_count']!=1 or self.contact_view_metadata['filter_count']!=1:
            raise RuntimeError('Unexpected ball/table contact view: '+str(self.contact_view_metadata))
        self.ball_finger_contacts=SimulationManager.get_physics_sim_view().create_rigid_contact_view(
            self.object_prim_path,filter_patterns=['/World/Robot/panda_leftfinger','/World/Robot/panda_rightfinger'],max_contact_data_count=256)
        self._adhesion_pair_forces_n={'table':[0.,0.,0.],'left_finger':[0.,0.,0.],'right_finger':[0.,0.,0.]}
        self._adhesion_pair_magnitudes_n=dict(table=0.,left_finger=0.,right_finger=0.)
        self._adhesion_pair_sources=dict(table='none',left_finger='none',right_finger='none')
        self._adhesion_pair_gaps_m=dict(table=None,left_finger=None,right_finger=None)
        self.arm_ids=[self.robot.joint_names.index('panda_joint'+str(i)) for i in range(1,8)]
        self.finger_ids=[self.robot.joint_names.index('panda_finger_joint'+str(i)) for i in [1,2]]
        self.hand_id=self.robot.body_names.index('panda_hand');self.pinch_id=self.robot.body_names.index('panda_fingertip_centered')
        self.finger_body_ids=[self.robot.body_names.index('panda_leftfinger'),self.robot.body_names.index('panda_rightfinger')]
        self._normalize_masses()
        seed_q=np.array([0.,-.785,0.,-2.356,0.,1.571,.785]);pose,_=self.kinematics.forward(seed_q)
        source=initial_source.copy()
        self.source_position_m=source;self.target_position_m=source+np.array(c.target_offset_m)
        self._create_target_marker()
        self.grasp_reference_offset_z_m=max(0.,self.manifest['needles']['contact_length_m']/2-c.ball_radius_m+5e-6)
        self.grasp_position_m=source+np.array([0.,0.,self.grasp_reference_offset_z_m])
        self.grasp_target_position_m=self.target_position_m+np.array([0.,0.,self.grasp_reference_offset_z_m])
        self.reset()

    def _create_target_marker(self):
        """A fixed visible goal on the support, with no collision or pose feedback."""
        c=self.cfg
        center=np.asarray(self.target_position_m).copy()
        center[2]=self.support_top_z_m+0.15e-6
        span=2*c.ball_radius_m+16e-6
        width=2.0e-6
        paths=[]
        for axis in (0,1):
            for sign in (-1,1):
                translation=center.copy()
                translation[1-axis]+=sign*span/2
                size=np.array([width,width,.15e-6]);size[axis]=span+width
                path='/World/TargetMarker_'+str(axis)+'_'+str(sign).replace('-','m')
                cfg=sim.CuboidCfg(size=tuple(size*self.u),
                    visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.,.8,.75),
                        metallic=0.,roughness=.7))
                cfg.func(path,cfg,translation=tuple(translation*self.u))
                for prim in Usd.PrimRange(self.sim.stage.GetPrimAtPath(path)):
                    if prim.HasAPI(UsdPhysics.CollisionAPI):
                        UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
                    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        raise RuntimeError('Goal marker must not be a dynamic rigid body')
                paths.append(path)
        self.target_marker_manifest=dict(paths=paths,center_surface_m=center.tolist(),
            span_m=span,line_width_m=width,collision_enabled=False,
            scope='Fixed task target rendered in RGB; no object-state feedback',
            goal_semantics='Marker surface center plus declared cube half-side gives desired object center')

    def _normalize_masses(self):
        raw=float(self.ball.root_physx_view.get_masses()[0,0]);expected=self.cfg.ball_mass_kg*self.m
        applied=False
        if raw<expected/100:
            ids=torch.tensor([0],device=self.device,dtype=torch.long)
            for body in [self.robot,self.ball]:
                view=body.root_physx_view;view.set_masses(view.get_masses()*self.m,ids);view.set_inertias(view.get_inertias()*self.m,ids)
            applied=True
        self.finger_inertial_audit=dict(mode=self.cfg.finger_inertial_model,applied=False)
        if self.cfg.finger_inertial_model=='mesh-composite':
            from .finger_mass_geometry import reconstruct_finger_mass_properties
            reconstruction=reconstruct_finger_mass_properties(self.root,self.cfg.robot_scale)
            view=self.robot.root_physx_view
            original_mass=view.get_masses().clone();original_com=view.get_coms().clone();original_inertia=view.get_inertias().clone()
            mass=original_mass.clone();com=original_com.clone();inertia=original_inertia.clone()
            for name,properties in reconstruction['fingers'].items():
                idx=self.robot.body_names.index(name)
                mass[0,idx]=properties['mass_kg']*self.m
                com[0,idx,:3]=torch.as_tensor(np.asarray(properties['com_m'])*self.u,device=com.device,dtype=com.dtype)
                tensor=np.asarray(properties['inertia_body_kg_m2'])*self.m*self.u**2
                inertia[0,idx]=torch.as_tensor(tensor.flatten(order='F'),device=inertia.device,dtype=inertia.dtype)
            ids=torch.tensor([0],device=mass.device,dtype=torch.long)
            view.set_masses(mass,ids);view.set_coms(com,ids);view.set_inertias(inertia,ids)
            actual_mass=view.get_masses().clone();actual_com=view.get_coms().clone();actual_inertia=view.get_inertias().clone()
            for name,properties in reconstruction['fingers'].items():
                idx=self.robot.body_names.index(name)
                checks=[np.allclose(actual_mass[0,idx].cpu().numpy()/self.m,properties['mass_kg'],rtol=1e-4,atol=1e-15),
                    np.allclose(actual_com[0,idx,:3].cpu().numpy()/self.u,properties['com_m'],rtol=1e-4,atol=1e-10),
                    np.allclose(actual_inertia[0,idx].cpu().numpy().reshape(3,3,order='F')/(self.m*self.u**2),properties['inertia_body_kg_m2'],rtol=1e-3,atol=1e-18)]
                if not all(checks):raise RuntimeError('Composite finger property readback failed: '+name+' '+str(checks))
            other=[i for i in range(len(self.robot.body_names)) if i not in self.finger_body_ids]
            if not torch.equal(actual_mass[:,other],original_mass[:,other]) or not torch.allclose(actual_com[:,other,:3],original_com[:,other,:3],rtol=1e-6,atol=1e-7) or not torch.allclose(actual_inertia[:,other],original_inertia[:,other],rtol=1e-5,atol=1e-10):
                raise RuntimeError('Composite update changed other body inertial properties')
            self.finger_inertial_audit=dict(mode=self.cfg.finger_inertial_model,applied=True,reconstruction=reconstruction,
                readback_checked=True,original_mass_kg=(original_mass[0,self.finger_body_ids]/self.m).cpu().tolist(),
                actual_mass_kg=(actual_mass[0,self.finger_body_ids]/self.m).cpu().tolist(),
                actual_com_m=(actual_com[0,self.finger_body_ids,:3]/self.u).cpu().tolist(),
                actual_inertia_kg_m2=(actual_inertia[0,self.finger_body_ids]/(self.m*self.u**2)).cpu().tolist())
        masses=self.robot.root_physx_view.get_masses()[0].detach().cpu().numpy()/self.m
        self.mass_audit=dict(finger_inertial_model=self.finger_inertial_audit,initial_raw_ball_mass=raw,normalization_applied=applied,expected_ball_mass_kg=self.cfg.ball_mass_kg,
            ball_com_local_stage=self.ball.root_physx_view.get_coms().cpu().tolist(),
            ball_inertia_kg_m2=(self.ball.root_physx_view.get_inertias()/(self.m*self.u**2)).cpu().tolist(),
            analytic_sphere_inertia_kg_m2=self.cfg.object_inertia_kg_m2 if self.cfg.object_shape=='sphere' else None,
            analytic_object_inertia_kg_m2=self.cfg.object_inertia_kg_m2,object_shape=self.cfg.object_shape,
            actual_ball_mass_kg=float(self.ball.root_physx_view.get_masses()[0,0])/self.m,
            robot_body_masses_kg=dict(zip(self.robot.body_names,masses.tolist())),
            finger_dynamics_reference_robot_scale=self.manifest['needles']['finger_dynamics_reference_robot_scale'])
        if not np.isclose(self.mass_audit['actual_ball_mass_kg'],self.cfg.ball_mass_kg,rtol=1e-4,atol=1e-15):raise RuntimeError('Ball mass unit audit failed')

    def reset(self,seed=31,*,hand_offset_m=None,aperture_m=None,object_offset_xy_m=None):
        self.surface_bonds=[SurfaceBond(), SurfaceBond()]
        c=self.cfg;self.episode_id=int(seed);self.physics_ticks=0;self.step_count=0
        self.reset_history=dict(declared_source_m=self.source_position_m.tolist(),
            pre_reset_position_m=(self.ball.data.root_pos_w[0]/self.u).cpu().tolist(),
            pre_reset_velocity_m_s=(self.ball.data.root_lin_vel_w[0]/self.u).cpu().tolist(),
            pre_reset_angular_velocity_rad_s=self.ball.data.root_ang_vel_w[0].cpu().tolist(),
            spawn_at_declared_source=True)
        # Explicit reset curricula only. Nominal evaluation keeps the original
        # 300 um approach and opening; no reset setting is read from outcomes.
        offset=np.array([0.,0.,300e-6]) if hand_offset_m is None else np.asarray(hand_offset_m,dtype=float)
        if offset.shape!=(3,) or not np.isfinite(offset).all() or offset[2]<0:
            raise ValueError('Reset hand offset must be a finite, nonnegative-height xyz')
        object_offset=np.zeros(3)
        if object_offset_xy_m is not None:
            xy=np.asarray(object_offset_xy_m,dtype=float)
            if xy.shape!=(2,) or not np.isfinite(xy).all() or np.abs(xy).max()>25e-6:
                raise ValueError('Declared curriculum source offset is bounded to 25 um per axis')
            object_offset[:2]=xy
        reset_source=self.source_position_m+object_offset
        self.commanded_position_m=self.grasp_position_m+object_offset+offset
        self.commanded_yaw=0.;self.commanded_aperture_m=(min(2*c.ball_radius_m+100e-6,.95e-3)
            if aperture_m is None else float(aperture_m))
        if not 2*c.ball_radius_m+2e-6<=self.commanded_aperture_m<=.95e-3:
            raise ValueError('Curriculum reset must begin with fingers clear of the object')
        self.reset_history['curriculum']=dict(hand_offset_m=offset.tolist(),
            object_offset_xy_m=object_offset[:2].tolist(),aperture_m=self.commanded_aperture_m,
            nominal=hand_offset_m is None and aperture_m is None and object_offset_xy_m is None)
        q=np.array([0.,-.785,0.,-2.356,0.,1.571,.785]);limits=self.robot.data.joint_pos_limits[0,self.arm_ids].cpu().numpy()
        for _ in range(200):q=self.kinematics.solve(q,self.commanded_position_m,quaternion_down(0.),c.robot_scale,limits)
        fk,_=self.kinematics.forward(q);self.reset_ik_error_m=float(np.linalg.norm(fk[:3,3]-self.commanded_position_m))
        if self.reset_ik_error_m>2e-6:raise RuntimeError('Declared reset unreachable with original Mini arm')
        state=self.robot.data.default_joint_pos.clone();state[0,self.arm_ids]=torch.as_tensor(q,device=self.device,dtype=state.dtype)
        state[0,self.finger_ids]=self.commanded_aperture_m*.5*self.u
        self.robot.write_joint_state_to_sim(state,torch.zeros_like(state));self.robot.reset()
        self.robot.set_joint_position_target(state);self.robot.set_joint_effort_target(torch.zeros_like(state))
        self.virtual_joints=q.copy();self.last_arm_velocity=np.zeros(7)
        self.last_executed_action=np.zeros(5,dtype=np.float32)
        self.first_tick_diagnostics=[]
        self.control_contact_summary=None
        ball_state=torch.zeros((1,13),device=self.device);ball_state[0,:3]=torch.as_tensor(reset_source*self.u,device=self.device);ball_state[0,3]=1.
        self.ball.write_root_state_to_sim(ball_state);self.ball.reset()
        self.robot.write_data_to_sim();self.ball.write_data_to_sim();self.robot.update(c.dt);self.ball.update(c.dt)
        self.render();return self.diagnostics()

    def _physics_tick(self,action):
        c=self.cfg;self.commanded_position_m+=action[:3]*c.max_translation_speed_m_s*c.dt
        self.commanded_yaw+=action[3]*c.max_yaw_speed_rad_s*c.dt
        self.commanded_aperture_m=float(np.clip(self.commanded_aperture_m+action[4]*c.max_aperture_speed_m_s*c.dt,0.,.95e-3))
        old=self.virtual_joints.copy();limits=self.robot.data.joint_pos_limits[0,self.arm_ids].cpu().numpy()
        new=self.kinematics.solve(old,self.commanded_position_m,quaternion_down(self.commanded_yaw),c.robot_scale,limits)
        targets=self.robot.data.joint_pos.clone();targets[0,self.arm_ids]=torch.as_tensor(new,device=self.device,dtype=targets.dtype)
        targets[0,self.finger_ids]=self.commanded_aperture_m*.5*self.u
        self.robot.set_joint_position_target(targets);self.robot.set_joint_effort_target(torch.zeros_like(targets))
        velocity=(new-old)/c.dt;self.last_arm_velocity=velocity
        # Opt-in diagnostic retains arm contact reactions, with unchanged drives.
        if c.arm_servo_mode=='ideal-reference':
            self.robot.write_joint_state_to_sim(torch.as_tensor(old[None],device=self.device,dtype=targets.dtype),
                torch.as_tensor(velocity[None],device=self.device,dtype=targets.dtype),joint_ids=self.arm_ids)
        self.robot.set_joint_velocity_target(torch.as_tensor(velocity[None],device=self.device,dtype=targets.dtype),joint_ids=self.arm_ids)
        self.virtual_joints=new
        self._apply_adhesion_wrenches()
        self.robot.write_data_to_sim();self.ball.write_data_to_sim()
        self.sim.step(render=False);self.robot.update(c.dt);self.ball.update(c.dt);self.physics_ticks+=1
        if self.physics_ticks<=20:
            self.first_tick_diagnostics.append(dict(tick=self.physics_ticks,
                position_m=(self.ball.data.root_pos_w[0]/self.u).cpu().tolist(),
                velocity_m_s=(self.ball.data.root_lin_vel_w[0]/self.u).cpu().tolist(),
                angular_velocity_rad_s=self.ball.data.root_ang_vel_w[0].cpu().tolist(),
                table_contact=self._contact_diagnostic()))

    def _apply_adhesion_wrenches(self):
        """Apply balanced, finite-range synthetic attraction from measured gaps."""
        self._adhesion_pair_forces_n={'table':[0.,0.,0.],'left_finger':[0.,0.,0.],'right_finger':[0.,0.,0.]}
        self._adhesion_pair_magnitudes_n=dict(table=0.,left_finger=0.,right_finger=0.)
        self._adhesion_pair_sources=dict(table='none',left_finger='none',right_finger='none')
        self._adhesion_pair_gaps_m=dict(table=None,left_finger=None,right_finger=None)
        if self.cfg.adhesion_mode=='off':
            return
        bp=self.ball.data.root_pos_w[0].detach().cpu().numpy()/self.u
        object_com_local=local_com_position(self.ball.root_physx_view.get_coms())/self.u
        object_quat=self.ball.data.root_quat_w[0].detach().cpu().numpy()
        object_com=bp+rotate(object_quat,object_com_local)
        radius=self.cfg.ball_radius_m
        object_extent=radius
        if self.cfg.object_shape=='cube':
            quat=self.ball.data.root_quat_w[0].detach().cpu().numpy()
            object_extent=radius*sum(abs(rotate(quat,np.eye(3)[i])[2]) for i in range(3))
        gap=bp[2]-self.support_top_z_m-object_extent
        if self.support_manifest:
            center=np.asarray(self.support_manifest['center_m']);half=self.support_manifest['size_m']/2
            on_top=np.all(np.abs(bp[:2]-center[:2])<=half+object_extent)
        else:on_top=True
        mag,force=finite_adhesion_force(gap,[0.,0.,1.],self.cfg.table_adhesion_peak_n,self.cfg.adhesion_range_m,
            self.cfg.adhesion_overlap_tolerance_m) if on_top else (0.,np.zeros(3))
        self._adhesion_pair_magnitudes_n['table']=mag
        self._adhesion_pair_forces_n['table']=force.tolist()
        self._adhesion_pair_sources['table']='support-gap' if mag else 'none'
        self._adhesion_pair_gaps_m['table']=float(gap) if mag else None
        finger_forces=torch.zeros((1,len(self.robot.body_names),3),device=self.device,dtype=torch.float32)
        finger_torques=torch.zeros_like(finger_forces)
        object_force=np.asarray(force,dtype=float)
        table_point=np.array([bp[0],bp[1],self.support_top_z_m])
        object_torque=np.cross(table_point-object_com,force)
        candidates=[None,None]
        for side,body_id,filter_index,key,sign in [('left',self.finger_body_ids[0],0,'left_finger',1),('right',self.finger_body_ids[1],1,'right_finger',-1)]:
            _,points,_,separation,counts,starts=self.ball_finger_contacts.get_contact_data(self.cfg.dt)
            count=int(counts[0,filter_index].item());start=int(starts[0,filter_index].item())
            if count:
                contact_points,gaps=contact_point_samples(points[start:start+count],separation[start:start+count],self.u)
                eligible=(gaps>=-self.cfg.adhesion_overlap_tolerance_m)&(gaps<=self.cfg.adhesion_range_m)
                weights=np.where(eligible,(1.-np.clip(gaps/self.cfg.adhesion_range_m,0.,1.))**2,0.)
            else:
                weights=np.zeros(1)
            if np.any(weights):
                touching=(gaps<=0.) & (gaps>=-self.cfg.adhesion_overlap_tolerance_m)
                if np.any(touching): candidates[filter_index]=contact_points[touching].mean(axis=0)
                center=np.average(contact_points,axis=0,weights=weights)
                normal=object_com-center;normal/=max(float(np.linalg.norm(normal)),1e-12)
                point=np.average(contact_points,axis=0,weights=weights)
                effective_gap=float(np.average(gaps,weights=weights))
                source='near-contact-sample' if effective_gap > 0.0 else 'contact-sample'
            elif self.cfg.object_shape=='cube':
                # Contact views are discrete. Estimate the blunt-tip gap so
                # attraction starts within the declared range before PhysX
                # emits a collision sample.
                finger_origin=self.robot.data.body_pos_w[0,body_id].detach().cpu().numpy()/self.u
                finger_quat=self.robot.data.body_quat_w[0,body_id].detach().cpu().numpy()
                tip_local=np.array([0.,sign*2.5e-6,self.manifest['needles']['finger_local_tip_z_m']])
                tip=finger_origin+rotate(finger_quat,tip_local)
                effective_gap,point,normal=oriented_box_surface_gap(
                    tip,bp,object_quat,self.cfg.ball_radius_m,feature_radius_m=2.5e-6)
                if effective_gap < -self.cfg.adhesion_overlap_tolerance_m or effective_gap > self.cfg.adhesion_range_m:
                    continue
                center=(tip+point)*.5
                # A cohesive bridge can carry a small tangential load while a
                # tip separates. Use the tip-to-object direction for this
                # pre-contact branch; this lets a held cube follow a lifted
                # tip before the finite rupture range is exceeded.
                bridge_normal=object_com-tip
                bridge_length=float(np.linalg.norm(bridge_normal))
                if bridge_length > 1e-15:
                    normal=bridge_normal/bridge_length
                source='precontact-geometry'
            else:
                continue
            finger_origin=self.robot.data.body_pos_w[0,body_id].detach().cpu().numpy()/self.u
            finger_quat=self.robot.data.body_quat_w[0,body_id].detach().cpu().numpy()
            finger_com_local=local_com_position(self.robot.root_physx_view.get_coms(),body_id)/self.u
            finger_com=finger_origin+rotate(finger_quat,finger_com_local)
            pair=pair_adhesion_wrenches(effective_gap,point,object_com,finger_com,normal,
                self.cfg.finger_adhesion_peak_n,self.cfg.adhesion_range_m,self.cfg.adhesion_overlap_tolerance_m)
            finger_on_object=pair['object_force_n'];magnitude=float(np.linalg.norm(finger_on_object))
            object_force+=finger_on_object;object_torque+=pair['object_torque_nm']
            finger_forces[0,body_id]=torch.as_tensor(pair['other_force_n']*self.force_units,device=self.device,dtype=torch.float32)
            finger_torques[0,body_id]=torch.as_tensor(pair['other_torque_nm']*self.torque_units,device=self.device,dtype=torch.float32)
            self._adhesion_pair_magnitudes_n[key]=magnitude
            self._adhesion_pair_forces_n[key]=finger_on_object.tolist()
            self._adhesion_pair_gaps_m[key]=effective_gap
            self._adhesion_pair_sources[key]=source
        if not hasattr(self,'surface_bonds'):
            self.surface_bonds=[SurfaceBond(), SurfaceBond()]
        for i,body in enumerate(self.finger_body_ids):
            # Right jaw has a persistent adhesive pad. The opposite jaw keeps
            # the nominal finite-range attraction. This is a fixed material map.
            if i!=1:continue
            origin=self.robot.data.body_pos_w[0,body].detach().cpu().numpy()/self.u
            R=bond_rotation(self.robot.data.body_quat_w[0,body].detach().cpu().numpy())
            f,point=self.surface_bonds[i].step(bp,bond_rotation(object_quat),origin,R,
                candidates[i],self.cfg.dt,self.cfg.ball_mass_kg)
            if not np.any(f):continue
            local=local_com_position(self.robot.root_physx_view.get_coms(),body)/self.u
            com=origin+R@local
            object_force+=f
            object_torque+=np.cross(point-object_com,f)
            finger_forces[0,body]+=torch.as_tensor(-f*self.force_units,device=self.device,dtype=finger_forces.dtype)
            finger_torques[0,body]+=torch.as_tensor(np.cross(point-com,-f)*self.torque_units,device=self.device,dtype=finger_torques.dtype)
            key=('left_finger','right_finger')[i]
            net=np.array(self._adhesion_pair_forces_n[key])+f
            self._adhesion_pair_forces_n[key]=net.tolist()
            self._adhesion_pair_magnitudes_n[key]=float(np.linalg.norm(net))
            self._adhesion_pair_sources[key]='persistent-contact'
        ball_force=torch.as_tensor(object_force*self.force_units,device=self.device,dtype=torch.float32).reshape(1,1,3)
        ball_torque=torch.as_tensor(object_torque*self.torque_units,device=self.device,dtype=torch.float32).reshape(1,1,3)
        self.ball.set_external_force_and_torque(ball_force,ball_torque,is_global=True)
        self.robot.set_external_force_and_torque(finger_forces,finger_torques,is_global=True)

    def _contact_diagnostic(self,view=None,filter_index=0):
        view=self.ball_table_contacts if view is None else view
        f,p,n,s,counts,starts=view.get_contact_data(self.cfg.dt)
        count=int(counts[0,filter_index].item());start=int(starts[0,filter_index].item());end=start+count
        normal=(f[start:end]*n[start:end]/self.force_units).detach().cpu().numpy().copy()
        points=(p[start:end]/self.u).detach().cpu().numpy().copy()
        normals=n[start:end].detach().cpu().numpy().copy()
        separation=(s[start:end]/self.u).detach().cpu().numpy().copy()
        ff,fp,fc,fs=view.get_friction_data(self.cfg.dt)
        nf=int(fc[0,filter_index].item());sf=int(fs[0,filter_index].item())
        friction=(ff[sf:sf+nf]/self.force_units).detach().cpu().numpy().copy()
        friction_points=(fp[sf:sf+nf]/self.u).detach().cpu().numpy().copy()
        com=(self.ball.data.root_pos_w[0]/self.u).cpu().numpy()
        torque=np.cross(points-com,normal).sum(axis=0)+np.cross(friction_points-com,friction).sum(axis=0)
        return dict(scope='Isolated truth diagnostic only; never model inputs or supervision',
            resolved_filter=view.filter_paths[0][filter_index],count=count,normal_force_N=normal.tolist(),
            point_m=points.tolist(),normal=normals.tolist(),separation_m=separation.tolist(),
            friction_force_N=friction.tolist(),friction_point_m=friction_points.tolist(),
            summed_force_N=(normal.sum(axis=0)+friction.sum(axis=0)).tolist(),torque_about_com_Nm=torque.tolist())

    def finger_contact_diagnostic(self):
        view=self.ball_finger_contacts
        result=dict(scope='Isolated geometry/contact audit only; never observations or auxiliary supervision',
            filter_paths=view.filter_paths,sensor_count=view.sensor_count,filter_count=view.filter_count,
            finger_body_positions_m=(self.robot.data.body_pos_w[0,self.finger_body_ids]/self.u).cpu().tolist(),
            finger_body_quaternions_wxyz=self.robot.data.body_quat_w[0,self.finger_body_ids].cpu().tolist())
        if view.sensor_count!=1 or view.filter_count!=2:
            result['error']='Unexpected native finger contact view dimensions';return result
        result['contacts']=[self._contact_diagnostic(view,i) for i in range(2)]
        return result

    def step(self,action):
        action=np.asarray(action,dtype=float)
        if action.shape!=(5,) or not np.isfinite(action).all() or np.max(np.abs(action))>1:raise ValueError('Expected normalized finite action5')
        self.last_executed_action=action.astype(np.float32,copy=True)
        minima=[None,None];peak_ticks=[None,None];contact_ticks=[0,0]
        decimation=self.cfg.physics_hz//self.cfg.control_hz
        for _ in range(decimation):
            self._physics_tick(action)
            if self.cfg.physics_rate_contact_audit:
                _,_,_,separations,counts,starts=self.ball_finger_contacts.get_contact_data(self.cfg.dt)
                for side in range(2):
                    count=int(counts[0,side].item());start=int(starts[0,side].item())
                    if count:
                        contact_ticks[side]+=1
                        gap=float(separations[start:start+count].min().item())/self.u
                        if minima[side] is None or gap<minima[side]:
                            minima[side]=gap;peak_ticks[side]=self.physics_ticks
        self.control_contact_summary=dict(sample_hz=self.cfg.physics_hz,physics_ticks=decimation,
            minimum_separation_m=minima,peak_tick=peak_ticks,contact_tick_counts=contact_ticks,
            scope='Isolated PhysX contact diagnostic; no policy feedback') if self.cfg.physics_rate_contact_audit else None
        self.step_count+=1;return self.diagnostics()

    def move_target(self,position_m=None,yaw=None,aperture_m=None):
        return self.step(bounded_action(self.commanded_position_m,position_m,self.commanded_aperture_m,aperture_m,self.commanded_yaw,yaw,self.cfg))

    def render(self):
        c=self.cfg;center=self.source_position_m if hasattr(self,'source_position_m') else np.array([.00384,0.,self.tabletop_z_m+c.ball_radius_m])
        midpoint=center+np.asarray(c.target_offset_m)*.5
        # Frame the declared 300 um lift envelope with fixed calibration.
        # This is not tracking the true ball pose.
        detail_center=midpoint+np.array([0.,0.,150e-6])
        if self.support_manifest:
            detail_center=np.asarray(self.support_manifest['center_m'])+np.array([0.,0.,c.support_cube_size_m*.25])
        views={'fixed_detail':(detail_center+np.array([.0015,-.0022,.0015]),detail_center)}
        handpos=self.robot.data.body_pos_w[0,self.hand_id].detach().cpu().numpy()/self.u
        handquat=self.robot.data.body_quat_w[0,self.hand_id].detach().cpu().numpy()
        tip=self.manifest['needles']['hand_to_tip_m']-self.grasp_reference_offset_z_m
        views['wrist']=(handpos+rotate(handquat,np.array([.0012,-.0015,tip-.001])),
                        handpos+rotate(handquat,np.array([0.,0.,tip+.00015])))
        from scipy.spatial.transform import Rotation
        hand_rotation=Rotation.from_quat(np.roll(handquat,-1)).as_matrix()
        self._preview_hand_mounts={}
        for name,profile in WRIST_PREVIEW_PROFILES.items():
            eye_local,target_local,optical_local=preview_hand_mount(profile,tip)
            views[name]=(handpos+hand_rotation@eye_local,handpos+hand_rotation@target_local)
            self._preview_hand_mounts[name]=dict(eye_local_m=eye_local.tolist(),target_local_m=target_local.tolist(),rotation_hand_from_optical=optical_local.tolist())
        for name,(eye,target) in views.items():
            if name in WRIST_PREVIEW_PROFILES:
                optical_local=np.asarray(self._preview_hand_mounts[name]['rotation_hand_from_optical'])
                quaternion=np.roll(Rotation.from_matrix(hand_rotation@optical_local).as_quat(),1)
                self.cameras[name].set_world_poses(positions=torch.as_tensor(eye[None]*self.u,device=self.device,dtype=torch.float32),
                    orientations=torch.as_tensor(quaternion[None],device=self.device,dtype=torch.float32),convention='ros')
            else:
                self.cameras[name].set_world_poses_from_view(eyes=torch.as_tensor(eye[None]*self.u,device=self.device,dtype=torch.float32),
                    targets=torch.as_tensor(target[None]*self.u,device=self.device,dtype=torch.float32))
        self._last_camera_view_poses={name:(np.array(eye,copy=True),np.array(target,copy=True))
            for name,(eye,target) in views.items()}
        self.sim.render();result={}
        self._last_camera_to_world_cv={}
        for name,camera in self.cameras.items():
            camera.update(0.,force_recompute=True)
            # Isaac ROS convention is the optical frame: right, down, forward.
            # Intrinsics and pose come from the same rendered camera sample.
            quaternion=getattr(camera.data,'quat_w_ros',None)
            if quaternion is None:
                raise RuntimeError('Rendered camera must expose optical-frame quat_w_ros')
            quaternion=quaternion[0].detach().cpu().numpy()
            rotation=np.stack([rotate(quaternion,axis) for axis in np.eye(3)],axis=1)
            transform=np.eye(4,dtype=np.float32)
            transform[:3,:3]=rotation
            transform[:3,3]=camera.data.pos_w[0].detach().cpu().numpy()/self.u
            self._last_camera_to_world_cv[name]=transform
            result[name]=camera.data.output['rgb'][0,:,:,:3].detach().cpu().numpy().astype(np.uint8)
        self._last_render_step=self.step_count
        return result

    def diagnostics(self):
        bp=self.ball.data.root_pos_w[0].detach().cpu().numpy()/self.u
        bv=self.ball.data.root_lin_vel_w[0].detach().cpu().numpy()/self.u
        pinch=self.robot.data.body_pos_w[0,self.pinch_id].detach().cpu().numpy()/self.u
        tips=[]
        for sign,idx in zip([1,-1],self.finger_body_ids):
            pos=self.robot.data.body_pos_w[0,idx].cpu().numpy()/self.u;q=self.robot.data.body_quat_w[0,idx].cpu().numpy()
            tips.append((pos+rotate(q,np.array([0.,sign*2.5e-6,self.manifest['needles']['finger_local_tip_z_m']]))).tolist())
        quat=self.ball.data.root_quat_w[0].cpu().numpy()
        extent=self.cfg.ball_radius_m
        if self.cfg.object_shape=='cube':extent*=sum(abs(rotate(quat,np.eye(3)[i])[2]) for i in range(3))
        support_runtime=None
        if self.support_manifest:
            transform=UsdGeom.XformCache().GetLocalToWorldTransform(self.sim.stage.GetPrimAtPath(self.support_root_path))
            center=np.asarray(transform.ExtractTranslation())/self.u
            support_runtime=dict(center_m=center.tolist(),displacement_m=float(np.linalg.norm(center-np.asarray(self.support_manifest['center_m']))),
                rigid_body_api=self.sim.stage.GetPrimAtPath(self.support_root_path).HasAPI(UsdPhysics.RigidBodyAPI))
        return dict(schema='native-mini-arm-review-diagnostic-v2',episode_id=self.episode_id,step=self.step_count,
            physics_ticks=self.physics_ticks,sim_time_s=self.physics_ticks*self.cfg.dt,phase=self.phase,
            physics_rate_contact_summary=self.control_contact_summary,
            object_position_m=bp.tolist(),object_velocity_m_s=bv.tolist(),object_radius_m=self.cfg.ball_radius_m if self.cfg.object_shape=='sphere' else None,
            object_shape=self.cfg.object_shape,object_size_m=[2*self.cfg.ball_radius_m]*3,object_quaternion_wxyz=quat.tolist(),
            support=self.support_manifest,support_runtime=support_runtime,support_top_z_m=self.support_top_z_m,
            support_gap_m=float(bp[2]-self.support_top_z_m-extent),
            table_gap_semantics='Legacy alias: oriented object lower extent to support top plane',
            object_angular_velocity_rad_s=self.ball.data.root_ang_vel_w[0].cpu().numpy().tolist(),
            grasp_reference_offset_z_m=self.grasp_reference_offset_z_m,
            persistent_bonds=[dict(active=b.anchors is not None,formed=b.formed,broken=b.broken)
                for b in getattr(self,'surface_bonds',[])],
            contact_law=('Native PhysX contact, finite-range attraction and breakable finger surface bonds' if self.cfg.adhesion_mode!='off' else 'Native dry PhysX contact only'),
            adhesion_audit=dict(config=self.cfg.manifest()['adhesion'],pair_forces_n=self._adhesion_pair_forces_n,
                pair_magnitudes_n=self._adhesion_pair_magnitudes_n,material_calibrated=False,
                pair_sources=self._adhesion_pair_sources,
                pair_gaps_m=self._adhesion_pair_gaps_m,
                applied_to_contact_or_submicron_precontact_geometry=True,never_policy_input=True),
            tabletop_collision_z_m=self.tabletop_z_m,table_gap_m=float(bp[2]-self.support_top_z_m-extent),
            commanded_position_m=self.commanded_position_m.tolist(),actual_pinch_position_m=pinch.tolist(),
            commanded_aperture_m=self.commanded_aperture_m,finger_joint_positions_m=(self.robot.data.joint_pos[0,self.finger_ids]/self.u).cpu().tolist(),
            finger_joint_velocities_m_s=(self.robot.data.joint_vel[0,self.finger_ids]/self.u).cpu().tolist(),
            finger_tip_positions_m=tips,arm_joint_positions_rad=self.robot.data.joint_pos[0,self.arm_ids].cpu().tolist(),
            arm_reference_velocity_rad_s=self.last_arm_velocity.tolist(),
            arm_tracking_error_m=float(np.linalg.norm(pinch-self.commanded_position_m)),
            finger_applied_effort_n=(self.robot.data.applied_torque[0,self.finger_ids]/self.force_units).cpu().tolist(),
            mass_audit=self.mass_audit,asset_sha256=self.asset_hashes,reset_ik_error_m=self.reset_ik_error_m,
            table_alignment=self.table_alignment,
            table_contact_settings=self.table_contact_settings,
            needle_collision_audit=self.needle_collision_audit,finger_cfm_audit=self.finger_cfm_audit,
            reset_history=self.reset_history,
            contact_view=self.contact_view_metadata,
            review_camera_calibration='Fixed hand-mounted wrist view, 24mm focal length, >=7.5mm aperture; no ball tracking',
            fixed_detail_calibration='Fixed source-target midpoint plus 150 um height, covers declared 300 um lift',
            review_light_intensity=dict(dome=1200.,distant_key=1200.),
            steel_softboxes=self.studio_lights,
            studio_environment_texture=str(self.studio_environment),
            robot_gravity_disabled=self.robot_gravity_disabled,arm_servo_model=self.cfg.arm_servo_mode,post_reset_arm_state_write=self.cfg.arm_servo_mode=='ideal-reference',
            fingers_and_ball='dynamic; no weld or post-reset state correction',material=self.material_manifest,
            qualifications='Scene inspection only; contact/time-step fidelity and task success unqualified; no learning')

    def close(self):
        self.sim.clear_all_callbacks();self.sim.clear_instance()
