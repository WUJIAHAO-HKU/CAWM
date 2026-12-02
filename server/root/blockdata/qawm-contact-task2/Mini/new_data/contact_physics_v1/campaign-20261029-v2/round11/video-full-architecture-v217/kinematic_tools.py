"""Explicit ideal-position tool approximation for a scripted demonstration.

The cube remains dynamic. Invisible copies of the original collision meshes
follow continuous robot motion through PhysX kinematic targets. The original
robot remains the visual and camera rig, without contact or adhesive loading.
This is NOT the paper's force-limited dynamic articulation evaluation.
"""
import json
import numpy as np

def install(env, output):
    import torch
    from pxr import Usd,UsdGeom,UsdPhysics,Sdf,PhysxSchema,Gf
    from isaacsim.core.simulation_manager import SimulationManager
    stage=env.sim.stage
    guard=getattr(env.sim,'_disable_app_control_on_stop_handle',False)
    env.sim._disable_app_control_on_stop_handle=True
    env.sim.stop()
    import omni.kit.app
    omni.kit.app.get_app().update()
    layer=stage.GetEditTarget().GetLayer();flat=stage.Flatten()
    cache=UsdGeom.XformCache()
    paths=[]
    for i,side in enumerate(['left','right']):
        source='/World/Robot/panda_'+side+'finger'
        target='/World/DemoKinematicFinger'+str(i)
        body=UsdGeom.Xform.Define(stage,target)
        initial=cache.GetLocalToWorldTransform(stage.GetPrimAtPath(source))
        body.AddTranslateOp().Set(initial.ExtractTranslation())
        body.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(initial.ExtractRotationQuat())
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim()).CreateKinematicEnabledAttr(True)
        PhysxSchema.PhysxRigidBodyAPI.Apply(body.GetPrim()).CreateDisableGravityAttr(True)
        UsdGeom.Imageable(body.GetPrim()).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        for mesh in ['MiniNeedle','MiniNeedleTip']:
            src=source+'/'+mesh;dst=target+'/'+mesh
            Sdf.CopySpec(flat,src,layer,dst)
            prim=stage.GetPrimAtPath(dst)
            relative=cache.GetLocalToWorldTransform(stage.GetPrimAtPath(src))*cache.GetLocalToWorldTransform(stage.GetPrimAtPath(source)).GetInverse()
            xf=UsdGeom.Xformable(prim);xf.ClearXformOpOrder();xf.AddTransformOp().Set(relative)
            UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        paths.append(target)
    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith('/World/Robot/') and prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
    env.sim.reset();env.sim._disable_app_control_on_stop_handle=guard
    env.robot.update(env.cfg.dt);env.ball.update(env.cfg.dt)
    env._normalize_masses()
    view=SimulationManager.get_physics_sim_view()
    tools=view.create_rigid_body_view('/World/DemoKinematicFinger*')
    env.ball_table_contacts=view.create_rigid_contact_view(env.object_prim_path,filter_patterns=[env.support_contact_path],max_contact_data_count=64)
    env.ball_finger_contacts=view.create_rigid_contact_view(env.object_prim_path,filter_patterns=paths,max_contact_data_count=256)
    ids=torch.arange(2,device=env.device,dtype=torch.int32)
    ops=[]
    for path in paths:
        ordered=UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()
        ops.append((next(x for x in ordered if x.GetOpType()==UsdGeom.XformOp.TypeTranslate),
                    next(x for x in ordered if x.GetOpType()==UsdGeom.XformOp.TypeOrient)))
    def poses():
        p=env.robot.data.body_pos_w[0,env.finger_body_ids]
        q=env.robot.data.body_quat_w[0,env.finger_body_ids]
        return torch.cat([p,q[:,1:],q[:,:1]],dim=-1).contiguous()
    def targets(transform):
        for row,(translation,rotation) in zip(transform.detach().cpu().numpy(),ops):
            translation.Set(Gf.Vec3d(*map(float,row[:3])))
            rotation.Set(Gf.Quatd(float(row[6]),Gf.Vec3d(*map(float,row[3:6]))))
    def synchronize_reset():
        transform=poses();tools.set_transforms(transform,ids);targets(transform)
    original_force=env.robot.set_external_force_and_torque
    def reaction_to_ideal_support(force,torque,**kwargs):
        env._ideal_tool_reaction=dict(force=force.detach().cpu().tolist(),torque=torque.detach().cpu().tolist())
        return original_force(torch.zeros_like(force),torch.zeros_like(torque),**kwargs)
    env.robot.set_external_force_and_torque=reaction_to_ideal_support
    original_step=env._physics_tick
    def step(action):
        targets(poses())
        original_step(action)
        transform=tools.get_transforms()
        env._kinematic_tools_pose=transform.detach().cpu().tolist()
        env._kinematic_tools_velocity=tools.get_velocities().detach().cpu().tolist()
        env._kinematic_visual_offset_m=float(torch.linalg.vector_norm(transform[:,:3]-poses()[:,:3],dim=-1).max().cpu())/env.u
    env._physics_tick=step
    env._synchronize_kinematic_reset=synchronize_reset
    output.write_text(json.dumps(dict(
        scope='SCRIPTED DEMONSTRATION ONLY',actuation='Ideal prescribed-position kinematic tools',
        dynamic_cube=True,cube_pose_overwrites_after_reset=False,
        robot_contact_disabled=True,adhesive_tool_reaction='Absorbed by ideal position actuator; recorded separately',
        collision_meshes='Copies of original needle shaft and SDF tip',
        lag='Collision target follows the preceding measured robot pose; per-tick visual offset is recorded',
        formal_evaluation_compatible=False),indent=2))
