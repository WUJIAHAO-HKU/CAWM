"""Standalone illustrated-scene variant: passive needle-clearance slots.

Two 24 um wide, 100 um deep slots straddle the unchanged 50 um cube target.
No moving/hidden fixture and no change to adhesion or cube dynamics.
"""
import json
import numpy as np

def install(env,goal,output):
    import isaaclab.sim as sim
    from pxr import UsdGeom,UsdPhysics,PhysxSchema
    from isaacsim.core.simulation_manager import SimulationManager
    stage=env.sim.stage;guard=getattr(env.sim,'_disable_app_control_on_stop_handle',False)
    env.sim._disable_app_control_on_stop_handle=True;env.sim.stop()
    import omni.kit.app
    omni.kit.app.get_app().update()
    old=stage.GetPrimAtPath(env.support_contact_path)
    UsdPhysics.CollisionAPI(old).GetCollisionEnabledAttr().Set(False)
    UsdGeom.Imageable(stage.GetPrimAtPath(env.support_root_path)).MakeInvisible()
    root='/World/SlottedReceivingFixture'
    parent=UsdGeom.Xform.Define(stage,root).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(parent).CreateKinematicEnabledAttr(True)
    PhysxSchema.PhysxRigidBodyAPI.Apply(parent).CreateDisableGravityAttr(True)
    finger_paths=['/World/Robot/panda_leftfinger','/World/Robot/panda_rightfinger']
    for path in finger_paths:
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path)).CreateThresholdAttr(0.)
    center=np.array(env.support_manifest['center_m']);size=env.support_manifest['size_m']
    lo=center-size/2;hi=center+size/2;zsplit=hi[2]-100e-6
    xa,xb=goal[0]-12e-6,goal[0]+12e-6
    boxes=[(lo,[*hi[:2],zsplit]),
        ([lo[0],lo[1],zsplit],[xa,hi[1],hi[2]]),
        ([xb,lo[1],zsplit],hi)]
    for ya,yb in [(lo[1],goal[1]-120e-6),(goal[1]-26e-6,goal[1]+26e-6),(goal[1]+120e-6,hi[1])]:
        boxes.append(([xa,ya,zsplit],[xb,yb,hi[2]]))
    material=sim.RigidBodyMaterialCfg(static_friction=env.cfg.ball_friction,dynamic_friction=env.cfg.ball_friction,restitution=0.)
    for i,(aa,bb) in enumerate(boxes):
        aa=np.array(aa);bb=np.array(bb);assert np.all(bb>aa)
        shape=sim.CuboidCfg(size=tuple((bb-aa)*env.u),
            collision_props=sim.CollisionPropertiesCfg(contact_offset=env.cfg.contact_offset_m*env.u,rest_offset=0.),
            physics_material=material,
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.24,.29,.34),metallic=.7,roughness=.32))
        shape.func(root+'/Block'+str(i),shape,translation=tuple((aa+bb)*env.u/2))
    env.sim.reset();env.sim._disable_app_control_on_stop_handle=guard
    env.robot.update(env.cfg.dt);env.ball.update(env.cfg.dt);env._normalize_masses()
    view=SimulationManager.get_physics_sim_view()
    env.support_contact_path=root
    env.ball_table_contacts=view.create_rigid_contact_view(env.object_prim_path,filter_patterns=[root],max_contact_data_count=256)
    env.ball_finger_contacts=view.create_rigid_contact_view(env.object_prim_path,filter_patterns=['/World/Robot/panda_leftfinger','/World/Robot/panda_rightfinger'],max_contact_data_count=256)
    env._finger_fixture_contacts=view.create_rigid_contact_view(finger_paths,filter_patterns=[[root],[root]],max_contact_data_count=256)
    description=dict(scope='SCRIPTED SCENE VARIANT, NOT ORIGINAL BENCHMARK',
        type='Passive slotted receiving fixture',goal_center_m=np.asarray(goal).tolist(),
        slot_width_m=24e-6,slot_depth_m=100e-6,slot_y_ranges_m=[[-120e-6,-26e-6],[26e-6,120e-6]],
        purpose='Needle endpoints extend 50 um below the logged contact-center marker; slots allow supported downward release.',
        cube_and_adhesion_parameters_changed=False,
        solids_m=[dict(minimum=np.asarray(a).tolist(),maximum=np.asarray(b).tolist()) for a,b in boxes])
    output.write_text(json.dumps(description,indent=2))
