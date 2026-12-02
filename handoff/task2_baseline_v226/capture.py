"""Online contact dynamics and dual-camera recording in the native Isaac scene."""
from pathlib import Path
import argparse, ctypes, hashlib, json, os, traceback
import numpy as np
from boot import create

HERE=Path(__file__).resolve().parent
STEP=1/120
P64=ctypes.POINTER(ctypes.c_double)
def ptr(a):return np.ascontiguousarray(a,dtype=np.float64).ctypes.data_as(P64)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def commands(profile=None):
    profile=profile or json.loads((HERE/"placement.json").read_text())
    motion=HERE/'jaw_motion.dat'
    manifest=json.loads((HERE/'inputs.json').read_text())
    assert sha(motion)==manifest['input_sha256']
    t_and_pos=np.loadtxt(motion);t=t_and_pos[:,0]
    pos=t_and_pos[:,1:].reshape(-1,2,3).copy()
    def smooth(u):
        u=np.clip(u,0.,1.);return u**3*(10+u*(-15+6*u))
    transport=smooth((t-11.4)/3.7)[:,None]
    pos[:,:,0]+=profile['transport_x_um']*transport
    pos[:,:,1]+=profile['transport_y_um']*transport
    idx=round(18.7*1200)-1
    e=t[idx+1:]-18.7
    pos[idx+1:]=pos[idx]
    pos[idx+1:,:,0]+=(profile['cut_x_um']*smooth((e-.30)/1.25)+profile.get('peel_finish_um',0.)*smooth((e-1.55)/.65))[:,None]
    pos[idx+1:,:,2]+=(.8*smooth(e/.30)-profile['cut_z_um']*smooth((e-.30)/1.25)+100*smooth((e-2.2)/1.7))[:,None]
    # Same pad-centre commands as v219. Native needles terminate 2 um above each pad centre.
    pos[:,:,2]-=30.
    # Seeded low-frequency perturbations act on the commanded trajectory.
    # Phase windows have zero displacement and zero derivative at both ends.
    original=pos.copy()
    rng=np.random.default_rng(222)
    motion_audit=[]
    for lo,hi,amp in [(0,6.7,1.4),(6.7,10.9,.22),(10.9,11.4,.28),
                      (11.4,15.1,1.6),(15.1,16.7,.32),(16.7,18.7,0),
                      (18.7,19,.035),(19,20.9,.11),(20.9,22.6,.35)]:
        ix=(t>=lo)&(t<=hi);u=(t[ix]-lo)/(hi-lo);env=np.sin(np.pi*u)**2
        # A monotone time map changes speed without changing phase endpoints.
        tau=t[ix]+.048*(hi-lo)*env*np.sin(2*np.pi*u)
        assert np.all(np.diff(tau)>0)
        for jaw in range(2):
            for axis in range(3):pos[ix,jaw,axis]=np.interp(tau,t,original[:,jaw,axis])
        noise=np.zeros((len(u),3))
        for freq,weight in [(1.05,.72),(2.3,.28)]:
            noise+=weight*np.sin(2*np.pi*freq*(t[ix]-lo)[:,None]+rng.uniform(0,2*np.pi,3))
        noise*=amp*env[:,None]
        pos[ix]+=noise[:,None,:]
        motion_audit.append(dict(phase=[lo,hi],max_shared_offset_um=float(np.linalg.norm(noise,axis=1).max()),
            speed_multiplier_range=[float(np.diff(tau).min()*1200),float(np.diff(tau).max()*1200)]))
    manifest['motion_perturbation']=motion_audit
    # Retime the actual commands, not the movie. Shared offsets affect both
    # fingers equally. The two horizontal components keep independent phases,
    # including during symmetric opening and the withdrawn observation period.
    slow=np.arange(1,round(len(t)*1.5)+1)/1200.
    retimed=np.stack([np.interp(slow/1.5,t,pos[:,j,k]) for j in range(2) for k in range(3)],axis=1).reshape(-1,2,3)
    front=.39*np.sin(2*np.pi*.71*slow+.48)+.17*np.sin(2*np.pi*1.63*slow+1.08)
    lateral=.37*np.sin(2*np.pi*.92*slow+1.11)+.14*np.sin(2*np.pi*1.87*slow+.23)
    retimed[:,:,0]+=front[:,None];retimed[:,:,1]+=lateral[:,None]
    pos=retimed
    manifest['motion_perturbation'].append(dict(time_stretch=1.5,continuous_front_um=[-.56,.56],continuous_lateral_um=[-.51,.51],
        duration_s=slow[-1],axis_convention='world x forward and y lateral; shared offsets throughout all stages'))
    return pos, manifest

class SceneServo:
    def __init__(self,env):
        import torch
        from contact_physics_v1.arm_environment import quaternion_down,rotate
        self.th=torch;self.env=env;self.rotate=rotate;self.down=quaternion_down(0.)
        self.q=env.virtual_joints.copy()
        self.limits=env.robot.data.joint_pos_limits[0,env.arm_ids].cpu().numpy()
        self.state=env.robot.data.joint_pos.clone()
        initial=self.mounts()
        fk,_=env.kinematics.forward(self.q)
        self.translation=fk[:3,3]-initial.mean(axis=0)
        self.spread=np.linalg.norm(initial[1]-initial[0])-float(self.state[0,env.finger_ids].sum().cpu())/env.u
    def mounts(self):
        e=self.env
        data=self.th.cat([e.robot.data.body_pos_w[0,e.finger_body_ids]/e.u,e.robot.data.body_quat_w[0,e.finger_body_ids]],dim=1).cpu().numpy()
        z=e.manifest['needles']['finger_local_tip_z_m']+52e-6
        return np.array([s[:3]+self.rotate(s[3:],np.array([0.,sign*2.5e-6,z])) for s,sign in zip(data,[1,-1])])
    def drive(self,target):
        e=self.env;target_hand=target.mean(axis=0)+self.translation
        # Downward tool orientation, symmetric finger displacements.
        for _ in range(10):
            self.q=e.kinematics.solve(self.q,target_hand,self.down,e.cfg.robot_scale,self.limits)
            fk,_=e.kinematics.forward(self.q)
            if np.linalg.norm(fk[:3,3]-target_hand)<2e-10:break
        self.state[0,e.arm_ids]=self.th.as_tensor(self.q,device=e.device,dtype=self.state.dtype)
        self.state[0,e.finger_ids]=(np.linalg.norm(target[1]-target[0])-self.spread)*e.u*.5
        e.robot.write_joint_state_to_sim(self.state,self.th.zeros_like(self.state))
        e.sim.physics_sim_view.update_articulations_kinematic()
        e.sim.forward();e.robot.update(STEP)
        return self.mounts()

def record(a,out,b):
    import cv2, torch, omni.usd
    from pxr import UsdGeom,Gf
    cv2.setNumThreads(1)
    e=b.env;cmd,meta=commands()
    b.reset(2026112101)
    origin=np.array([*b.goal_center[:2],e.support_top_z_m])
    np.testing.assert_allclose(origin,meta['source_origin_m'],atol=2e-8,rtol=0)
    expected=origin+np.array(meta['initial_center_um'])*1e-6
    reset=b._reset_row(2026112101);reset['object_offset_xy_m']=(expected[:2]-e.source_position_m[:2]).tolist()
    e.reset(2026112101,**reset)
    initial=(e.ball.data.root_pos_w[0].cpu().numpy()/e.u-origin)*1e6
    servo=SceneServo(e)
    stage=omni.usd.get_context().get_stage()
    pad_ops=[]
    for label in ['Left','Right']:
        sphere=UsdGeom.Sphere.Define(stage,'/World/VdwContactPad'+label)
        sphere.CreateRadiusAttr(3.9e-6*e.u)
        sphere.CreateDisplayColorAttr([Gf.Vec3f(.78,.69,.34)])
        pad_ops.append(sphere.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble))
    lib=ctypes.CDLL(str(HERE/'backend.so'))
    lib.init.argtypes=[P64,P64];lib.init.restype=ctypes.c_void_p
    lib.advance.argtypes=[ctypes.c_void_p,P64,P64];lib.advance.restype=ctypes.c_int
    lib.finish.argtypes=[ctypes.c_void_p]
    measured=servo.drive(origin+cmd[0]*1e-6)
    ctx=lib.init(ptr(initial),ptr((measured-origin)*1e6))
    raw=out/'frames';raw.mkdir()
    errors=[];timeline=[]
    def save(name,data):(out/name).write_text(json.dumps(data,indent=2))
    save('motion.json',meta['motion_perturbation'])
    marker=e.target_marker_manifest
    marker_center=(np.array(marker['center_surface_m'])[:2]-origin[:2])*1e6
    marker_half=(marker['span_m']-marker['line_width_m'])*.5e6
    assert np.linalg.norm(marker_center)<.01 and 20<marker_half<50
    save('marker.json',dict(center_um=marker_center.tolist(),inner_half_span_um=marker_half,marker=marker))
    save('binding.json',dict(source_scene=b.plan['native_scene'],sensor_contract=b.plan['sensor_contract'],
         geometry='Native flat platform, cube, arm, fixed and wrist camera; two 3.9 um spherical contact-pad visuals at distal needles',
         integration='Native measured jaw mount poses drive v219 custom contact backend live. Backend owns cube and compliant pad dynamics. Original arm uses prescribed symmetric kinematics.',
         fixed_rate_Hz=120,contact_substeps_per_rgb=32000,contact_A_J=6e-20,d0_nm=1,
         origin_m=origin.tolist(),initial_um=initial.tolist(),old_cube_trajectory_input=False,
         solver_sha=sha(HERE/'contact.cpp'),binary_sha=sha(HERE/'backend.so'),command_sha=meta['input_sha256']))
    try:
        with (out/'trace.jsonl').open('w') as stream:
            for i,k in enumerate(range(9,len(cmd),10)):
                mounts=servo.drive(origin+cmd[k]*1e-6)
                local=(mounts-origin)*1e6
                error=float(np.linalg.norm(local-cmd[k],axis=1).max())
                errors.append(error)
                if error>2:raise RuntimeError(f'jaw mount tracking error {error:.4f} um at frame {i}; {local} vs {cmd[k]}')
                y=np.zeros(30,dtype=np.float64)
                if lib.advance(ctx,ptr(local),ptr(y))!=0:raise RuntimeError('local contact backend failed')
                world=origin+y[:3]*1e-6
                state=np.r_[world*e.u,y[3:7],y[7:10]*1e-6*e.u,y[10:13]]
                e.ball.write_root_state_to_sim(torch.as_tensor(state[None],device=e.device,dtype=e.robot.data.joint_pos.dtype))
                for op,p in zip(pad_ops,y[13:19].reshape(2,3)):
                    op.Set(Gf.Vec3d(*((origin+p*1e-6)*e.u)))
                e.sim.forward();e.ball.update(STEP);e.physics_ticks=(i+1)*10
                images=e.render()
                readback=e.ball.data.root_pos_w[0].cpu().numpy()/e.u
                err=float(np.linalg.norm(world-readback)*1e6)
                if err>.025:raise RuntimeError(f'cube scene readback {err:.4f} um')
                views=['fixed_detail','wrist']
                row=dict(i=i,t=(i+1)/120,y=y.tolist(),mount_um=local.tolist(),error_um=error,
                     cube_readback_error_um=err,K=[e.cameras[v].data.intrinsic_matrices[0].cpu().tolist() for v in views],
                     T=[e._last_camera_to_world_cv[v].tolist() for v in views])
                timeline.append(row);stream.write(json.dumps(row)+'\n')
                for v in views:
                    ok,jpg=cv2.imencode('.jpg',images[v][...,::-1],[cv2.IMWRITE_JPEG_QUALITY,96]);assert ok
                    (raw/f'{i:04d}_{v}.jpg').write_bytes(jpg)
                if i%120==0:
                    stream.flush();print(i,row['t'],y[:3],y[20],error,flush=True)
        A=np.array([r['y'] for r in timeline]);times=np.array([r['t'] for r in timeline])
        o=np.flatnonzero((times>=16.7*1.5)&(times<=18.7*1.5))
        delta=A[o[-1]]-A[o[0]];stable=A[-120:]
        result=dict(frames=len(A),physics_seconds=times[-1],right_open_um=delta[17],left_open_um=delta[14],
            original_point_follow_um=delta[26],stable_xy_error_um=float(np.linalg.norm(A[-1,:2])),
            stable_drift_um=float(np.linalg.norm(stable[:,:3]-stable[0,:3],axis=1).max()),
            final_separated=bool((stable[:,20]<.001).all()),stable_support=bool((stable[:,23]>.01).all()),
            last_release_s=A[-1,28],max_mount_error_um=max(errors),lift_um=float(A[(times>11.4*1.5)&(times<15*1.5),24].max()),
            max_cube_readback_um=max(r['cube_readback_error_um'] for r in timeline))
        from edge_metrics import assess
        result['edge_placement']=assess(A,times,marker_center,marker_half)
        result['passed']=bool(result['frames']==len(cmd)//10 and result['final_separated'] and result['stable_support'] and result['stable_drift_um']<2 and result['edge_placement']['passed'] and result['lift_um']>10 and result['left_open_um']<-10 and result['right_open_um']>10 and result['original_point_follow_um']>.9*result['right_open_um'])
        save('result.json',result);print(result,flush=True)
    finally:lib.finish(ctx)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=False)
    b=None
    try:
        b=create(a,out);record(a,out,b)
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        if b is not None:b.close()
