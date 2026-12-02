"""Native Isaac v225 hybrid-scene state recording and fresh-process restoration."""
from pathlib import Path
from types import SimpleNamespace
import argparse,copy,ctypes,dataclasses,hashlib,json,os,random,sys,time,traceback
import numpy as np
HERE=Path(__file__).resolve().parent;V225=Path('/root/blockdata/qawm-video-v225')
sys.path.insert(0,str(V225))
from capture import commands,SceneServo,STEP
sys.path.insert(0,str(HERE))
from boot_recovery import create
P64=ctypes.POINTER(ctypes.c_double)
ORIGIN='synthetic_native_isaac_recovery'
ROOT=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/task2-baseline-sticky-v1')
CHECKPOINTS=(0,1200,3000,3480)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ptr(x):return x.ctypes.data_as(P64)
def library():
    lib=ctypes.CDLL(str(HERE/'recovery_backend.so'));lib.init.argtypes=[P64,P64];lib.init.restype=ctypes.c_void_p
    lib.advance.argtypes=[ctypes.c_void_p,P64,P64];lib.advance.restype=ctypes.c_int;lib.finish.argtypes=[ctypes.c_void_p]
    lib.export_state.argtypes=[ctypes.c_void_p,P64];lib.import_state.argtypes=[ctypes.c_void_p,P64,ctypes.c_int]
    assert lib.state_size()==75;return lib
def state_dump(lib,ctx):
    x=np.zeros(75,np.float64);assert lib.export_state(ctx,ptr(x))==75;return x
def write(path,x):Path(path).write_text(json.dumps(x,indent=2),encoding='utf8')
def capture_state(e,servo,lib,ctx,i,y,origin):
    import torch
    def host(x):return x.detach().cpu().clone()
    state=dict(data_origin=ORIGIN,formal=False,schema='v9-native-hybrid-complete-continuation',frame=i,next_frame=i+1,
      backend=state_dump(lib,ctx),backend_binary_sha256=sha(HERE/'recovery_backend.so'),last_backend_output=y.copy(),origin_m=origin.copy(),
      robot_root_state=host(e.robot.data.root_state_w),joint_pos=host(e.robot.data.joint_pos),joint_vel=host(e.robot.data.joint_vel),
      cube_root_state=host(e.ball.data.root_state_w),servo=dict(q=servo.q.copy(),state=host(servo.state),translation=servo.translation.copy(),spread=servo.spread),
      env={},rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()),
      cfg=dataclasses.asdict(e.cfg),units=dict(length_scale=e.u,mass_scale=e.m,root_state='Isaac scaled world coordinates; quaternion wxyz'),
      camera={name:dict(K=host(cam.data.intrinsic_matrices),position=host(cam.data.pos_w),quaternion_ros=host(cam.data.quat_w_ros)) for name,cam in e.cameras.items()},
      scene_asset_hashes=e.asset_hashes,physics_owner='v225 external contact backend; native Isaac articulation is prescribed kinematics',
      physics_clock=dict(physics_ticks=e.physics_ticks,frame_dt_s=STEP,contact_substeps_per_frame=32000,sim_time=float(e.sim.current_time),sim_step=int(e.sim.current_time_step_index)))
    for name in ('joint_pos_target','joint_vel_target','joint_effort_target'):
        if hasattr(e.robot.data,name):state[name]=host(getattr(e.robot.data,name))
    names=('physics_ticks','step_count','episode_id','phase','virtual_joints','last_arm_velocity','last_executed_action','commanded_position_m','commanded_yaw','commanded_aperture_m',
      '_adhesion_pair_forces_n','_adhesion_pair_magnitudes_n','_adhesion_pair_sources','_adhesion_pair_gaps_m','control_contact_summary','reset_history')
    for name in names:
        if hasattr(e,name):state['env'][name]=getattr(e,name)
    state['surface_bonds']=[dataclasses.asdict(b) if dataclasses.is_dataclass(b) else copy.deepcopy(vars(b)) for b in e.surface_bonds]
    return state
def restore_state(e,servo,lib,ctx,s):
    import torch
    assert s['data_origin']==ORIGIN and s['backend_binary_sha256']==sha(HERE/'recovery_backend.so')
    assert s['scene_asset_hashes']==e.asset_hashes
    to=lambda x:x.to(e.device)
    # The fixed articulation anchor is already reconstructed by the frozen USD.
    # Rewriting its rounded readback pose introduces a second transform roundtrip.
    if not torch.equal(e.robot.data.root_state_w.cpu(),s['robot_root_state']):
        raise RuntimeError('Frozen fixed-base root does not match reconstructed scene')
    e.robot.write_joint_state_to_sim(to(s['joint_pos']),to(s['joint_vel']))
    for key,method in [('joint_pos_target','set_joint_position_target'),('joint_vel_target','set_joint_velocity_target'),('joint_effort_target','set_joint_effort_target')]:
        if key in s:getattr(e.robot,method)(to(s[key]))
    e.ball.write_root_state_to_sim(to(s['cube_root_state']))
    for key,value in s['env'].items():setattr(e,key,value)
    for bond,values in zip(e.surface_bonds,s['surface_bonds']):
        for key,value in values.items():setattr(bond,key,value)
    servo.q=s['servo']['q'].copy();servo.state=to(s['servo']['state']);servo.translation=s['servo']['translation'].copy();servo.spread=s['servo']['spread']
    assert lib.import_state(ctx,ptr(s['backend']),75)==75
    assert np.array_equal(state_dump(lib,ctx),s['backend'])
    e.sim.physics_sim_view.update_articulations_kinematic();e.sim.forward();e.robot.update(STEP);e.ball.update(STEP)
    for name,p in s['camera'].items():e.cameras[name].set_world_poses(positions=to(p['position']),orientations=to(p['quaternion_ros']),convention='ros')
    random.setstate(s['rng']['python']);np.random.set_state(s['rng']['numpy']);torch.set_rng_state(s['rng']['torch']);torch.cuda.set_rng_state_all(s['rng']['cuda'])
    # v225 uses forward(), not native sim.step(); its PhysX clock remains zero.
    assert float(e.sim.current_time)==s['physics_clock']['sim_time'] and int(e.sim.current_time_step_index)==s['physics_clock']['sim_step']
def native_row(e):
    def a(x):return x.detach().cpu().numpy().copy()
    return dict(robot_root=a(e.robot.data.root_state_w),joint_pos=a(e.robot.data.joint_pos),joint_vel=a(e.robot.data.joint_vel),
      body_state=a(e.robot.data.body_state_w),cube_root=a(e.ball.data.root_state_w))
def render_sample(e,out,i):
    import cv2
    images=None
    for _ in range(3):images=e.render()
    result={}
    for name in ('fixed_detail','wrist'):
        p=out/f'frame-{i:04d}-{name}.png';assert cv2.imwrite(str(p),images[name][...,::-1])
        result[name]=dict(path=p.name,sha256=sha(p),K=e.cameras[name].data.intrinsic_matrices.cpu().tolist(),T=e._last_camera_to_world_cv[name].tolist())
    return result
def run(a,out,b):
    import torch,cv2,omni.usd,carb
    from pxr import UsdGeom,Gf
    e=b.env;cv2.setNumThreads(1);torch.set_num_threads(1)
    # Same deterministic single-frame render recipe for uninterrupted and resumed runs.
    settings=carb.settings.get_settings();settings.set('/rtx/post/aa/op',0)
    cmd,meta=commands();b.reset(2026112101);origin=np.array([*b.goal_center[:2],e.support_top_z_m])
    reset=b._reset_row(2026112101);reset['object_offset_xy_m']=(origin[:2]+np.array(meta['initial_center_um'])[:2]*1e-6-e.source_position_m[:2]).tolist();e.reset(2026112101,**reset)
    servo=SceneServo(e);stage=omni.usd.get_context().get_stage();pads=[]
    for label in ('Left','Right'):
        sphere=UsdGeom.Sphere.Define(stage,'/World/VdwContactPad'+label);sphere.CreateRadiusAttr(3.9e-6*e.u);sphere.CreateDisplayColorAttr([Gf.Vec3f(.78,.69,.34)]);pads.append(sphere.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble))
    measured=servo.drive(origin+cmd[0]*1e-6);initial=(e.ball.data.root_pos_w[0].cpu().numpy()/e.u-origin)*1e6
    lib=library();xx=np.ascontiguousarray(initial,dtype=np.float64);jj=np.ascontiguousarray((measured-origin)*1e6);ctx=lib.init(ptr(xx),ptr(jj))
    stage.GetRootLayer().Export(str(out/'scene.usda'))
    layers=[]
    for layer in stage.GetUsedLayers():
        p=Path(layer.realPath)
        if layer.realPath and p.is_file():layers.append(dict(path=str(p),sha256=sha(p)))
    write(out/'ASSET_BINDINGS.json',dict(scene_source=b.plan['native_scene'],sensor_contract=b.plan['sensor_contract'],assets=e.asset_hashes,used_layers=layers,
      runtime_config=dataclasses.asdict(e.cfg),root_stage_sha256=sha(out/'scene.usda')))
    start=0;restore_info=None
    if a.restore:
        s=torch.load(a.restore,map_location='cpu',weights_only=False);restore_state(e,servo,lib,ctx,s);start=s['next_frame'];origin=s['origin_m'];y=s['last_backend_output']
        for op,p in zip(pads,y[13:19].reshape(2,3)):op.Set(Gf.Vec3d(*((origin+p*1e-6)*e.u)))
        restore_info=dict(checkpoint=str(a.restore),sha256=sha(a.restore),restored_frame=s['frame'],native_state=native_row(e))
        np.savez_compressed(out/'restored_native_state.npz',**restore_info.pop('native_state'))
        render_sample(e,out,s['frame'])
    total=len(cmd)//10 if a.limit is None else min(len(cmd)//10,a.limit)
    rows=[];backend=[];outputs=[];mounts=[];frames=[];images={};begin=time.time()
    try:
        for i in range(start,total):
            k=9+i*10;measured=servo.drive(origin+cmd[k]*1e-6);local=np.ascontiguousarray((measured-origin)*1e6)
            y=np.zeros(30,np.float64);assert lib.advance(ctx,ptr(local),ptr(y))==0
            root=np.r_[(origin+y[:3]*1e-6)*e.u,y[3:7],y[7:10]*1e-6*e.u,y[10:13]]
            e.ball.write_root_state_to_sim(torch.as_tensor(root[None],device=e.device,dtype=e.robot.data.joint_pos.dtype))
            for op,p in zip(pads,y[13:19].reshape(2,3)):op.Set(Gf.Vec3d(*((origin+p*1e-6)*e.u)))
            e.sim.forward();e.ball.update(STEP);e.physics_ticks=(i+1)*10
            rows.append(native_row(e));backend.append(state_dump(lib,ctx));outputs.append(y.copy());mounts.append(local.copy());frames.append(i)
            if i in CHECKPOINTS or i in (0,total-1):
                images[str(i)]=render_sample(e,out,i)
                if not a.restore and i in CHECKPOINTS:torch.save(capture_state(e,servo,lib,ctx,i,y,origin),out/f'checkpoint-{i:04d}.pt')
            if i%120==0:print(json.dumps(dict(frame=i,total=total,elapsed_s=time.time()-begin,cube_um=y[:3].tolist())),flush=True)
        arrays={key:np.stack([r[key] for r in rows]) for key in rows[0]};arrays.update(frame=np.array(frames),backend_state=np.stack(backend),backend_output=np.stack(outputs),mount_um=np.stack(mounts))
        np.savez_compressed(out/'native_trace.npz',**arrays)
        outcome=dict(final_position_um=outputs[-1][:3].tolist(),final_attraction_nN=float(outputs[-1][20]),final_support_nN=float(outputs[-1][23]),final_release_time_s=float(outputs[-1][28]))
        write(out/'RESULT.json',dict(data_origin=ORIGIN,formal=False,completed=True,start=start,frames=len(rows),total=total,wall_s=time.time()-begin,outcome=outcome,images=images,restore=restore_info,
          backend_binary_sha256=sha(HERE/'recovery_backend.so'),source_sha256=sha(__file__),capture='native Isaac API state + all 75 external solver state scalars at every 120Hz scene tick',
          physics='Original v225 hybrid scene; custom backend owns cube/contact dynamics; no PhysX-integrated cube claim'))
    finally:lib.finish(ctx)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--restore',type=Path);p.add_argument('--limit',type=int);a=p.parse_args();a.root=ROOT
    a.output.mkdir(parents=True,exist_ok=False);b=None
    try:b=create(a,a.output);run(a,a.output,b)
    except BaseException:(a.output/'FAILURE.txt').write_text(traceback.format_exc());raise
    finally:
        if b:b.close()
