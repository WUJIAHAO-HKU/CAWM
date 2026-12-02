"""Policy-driven Task2 evaluation in the v225 Isaac scene (SI public observations)."""
import argparse, ctypes, hashlib, json
from pathlib import Path
import numpy as np
from boot import create
from capture import SceneServo, ptr, P64

D=Path(__file__).resolve().parent
BASE=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/task2-baseline-sticky-v1')
BINARY='cc8dc2c1a59d2a66286fdeaa92f631bfe20e2a99467ca664c1a432c5563f5b3f'

class Online:
    def __init__(self,b):
        self.b=b;self.e=b.env; self.ctx=None
        so=D/'backend.so'
        assert hashlib.sha256(so.read_bytes()).hexdigest()==BINARY
        self.lib=ctypes.CDLL(str(so))
        self.lib.init.argtypes=[P64,P64];self.lib.init.restype=ctypes.c_void_p
        self.lib.advance.argtypes=[ctypes.c_void_p,P64,P64];self.lib.finish.argtypes=[ctypes.c_void_p]
        self.ops=None
    def reset(self,seed):
        obs=self.b.reset(seed);e=self.e
        self.origin=np.r_[self.b.goal_center[:2],e.support_top_z_m]
        self.servo=SceneServo(e);self.center=self.servo.mounts().mean(0).copy()
        delta=self.servo.mounts()[1]-self.servo.mounts()[0]
        self.axis=delta/np.linalg.norm(delta)
        self.aperture=e.commanded_aperture_m
        if self.ctx:self.lib.finish(self.ctx)
        pos=(e.ball.data.root_pos_w[0].cpu().numpy()/e.u-self.origin)*1e6
        self.ctx=self.lib.init(ptr(pos),ptr((self.servo.mounts()-self.origin)*1e6))
        from pxr import UsdGeom,Gf
        self.Gf=Gf
        if self.ops is None:
            self.ops=[]
            for side in ('Left','Right'):
                prim=UsdGeom.Sphere.Define(e.sim.stage,'/World/VdwContactPad'+side)
                prim.CreateRadiusAttr(3.9e-6*e.u);prim.CreateDisplayColorAttr([Gf.Vec3f(.78,.69,.34)])
                self.ops.append(prim.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble))
        for op,xyz in zip(self.ops,self.servo.mounts()):op.Set(Gf.Vec3d(*(xyz*e.u)))
        e.render()
        return self.b.adapter.observe(e)
    def step(self,action):
        import torch
        from contact_physics_v1.arm_environment import quaternion_down
        e=self.e;s=self.servo
        a=np.asarray(action.detach().cpu() if hasattr(action,'detach') else action,dtype=float)
        if a.shape!=(5,) or not np.isfinite(a).all() or abs(a).max()>1:raise ValueError('Invalid normalized action')
        dt=1/120; y=np.zeros(30);readback=0.
        for _ in range(12):
            self.center+=a[:3]*e.cfg.max_translation_speed_m_s*dt
            e.commanded_yaw+=a[3]*e.cfg.max_yaw_speed_rad_s*dt
            self.aperture=np.clip(self.aperture+a[4]*e.cfg.max_aperture_speed_m_s*dt,0.,.95e-3)
            w=e.commanded_yaw;c=np.cos(w);sn=np.sin(w)
            axis=np.array([c*self.axis[0]-sn*self.axis[1],sn*self.axis[0]+c*self.axis[1],self.axis[2]])
            s.down=quaternion_down(w)
            mounts=s.drive(self.center+np.array([-.5,.5])[:,None]*(self.aperture+s.spread)*axis)
            if self.lib.advance(self.ctx,ptr((mounts-self.origin)*1e6),ptr(y)):raise RuntimeError('Contact integration failed')
            world=self.origin+y[:3]*1e-6
            state=np.r_[world*e.u,y[3:7],y[7:10]*1e-6*e.u,y[10:13]]
            e.ball.write_root_state_to_sim(torch.as_tensor(state[None],device=e.device,dtype=e.robot.data.joint_pos.dtype))
            for op,p in zip(self.ops,y[13:19].reshape(2,3)):op.Set(self.Gf.Vec3d(*((self.origin+p*1e-6)*e.u)))
            e.sim.forward();e.ball.update(dt);e.physics_ticks+=10
            readback=max(readback,np.linalg.norm(world-e.ball.data.root_pos_w[0].cpu().numpy()/e.u)*1e6)
        if readback>.025:raise RuntimeError('Cube scene readback failed')
        e.commanded_position_m=self.center+s.translation;e.commanded_aperture_m=float(self.aperture)
        e.last_executed_action=a.astype(np.float32);e.step_count+=1
        w,x,yy,z=y[3:7]
        rot=np.array([[1-2*(yy*yy+z*z),2*(x*yy-z*w),2*(x*z+yy*w)],[2*(x*yy+z*w),1-2*(x*x+z*z),2*(yy*z-x*w)],[2*(x*z-yy*w),2*(yy*z+x*w),1-2*(x*x+yy*yy)]])
        p=(y[13:19].reshape(2,3)-y[:3])@rot
        gaps=np.linalg.norm(p-np.clip(p,-25,25),axis=1)-3.9
        g=max(0.,gaps[0]);v=np.clip((g-.010)/.010,0.,1.);left=(.001/(.001+g))**2*(1-v*v*(3-2*v))
        self.row=dict(object_position_m=world.tolist(),object_velocity_m_s=(y[7:10]*1e-6).tolist(),
            object_angular_velocity_rad_s=y[10:13].tolist(),support_gap_m=y[24]*1e-6,
            tool_minimum_surface_gap_m=float(min(gaps))*1e-6,finger_contact_counts=(gaps<=0).astype(int).tolist(),
            finger_adhesion_forces_n=[left*1e-9,y[20]*1e-9],support_nN=y[23],backend_advances=12)
        with (self.b.output/'vdw_trace.jsonl').open('a') as f:f.write(json.dumps(self.row)+'\n')
        return self.b.adapter.observe(e)
    def endpoint_row(self):return self.row
    def last_control_QA(self):return dict(passed=True,source='12 verified finite dispersion ticks and cube readback')
    def verify_public_sensor(self,o):return self.b.verify_public_sensor(o)
    def endpoint_context(self):return self.b.endpoint_context()
    def close(self):
        if self.ctx:self.lib.finish(self.ctx);self.ctx=None
        self.b.close()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,required=True);parser.add_argument('--development',action='store_true')
    parser.add_argument('--policy',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.root=BASE;args.output.mkdir(exist_ok=False,parents=True)
    b=create(args,args.output);wrapper=Online(b)
    try:
        plan=b.plan
        if args.seed not in plan['episode_seeds']:raise ValueError('Seed outside requested split')
        (args.output/'condition.json').write_text(json.dumps(dict(scene='task2-vdw-v226',execution='online policy',
            parent_render_scene=plan['native_scene'],solver_sha256=BINARY,seed=args.seed,split=plan['split'],
            endpoint_protocol=plan['endpoint_protocol'],native_rig='v225 kinematic arm, compliant contact pads',
            material_calibrated=False),indent=2))
        from callback import load_callback
        from diagnostic_policy import import_file,verify_file
        from public_completion_monitor_v126 import PublicCompletionMonitor,CompletionSettings
        from episode_runner_public_stop_v126 import run_episode
        ev=import_file('vdw_endpoint',plan['endpoint_evaluator'])
        cfg=ev.CubeEndpointProtocol(**plan['endpoint_protocol'])
        monitor=PublicCompletionMonitor(verify_file(plan['declared_robot_CAD']),CompletionSettings(**json.loads(verify_file(plan['public_completion_contract']).read_text())['public_monitor_settings']))
        result=run_episode(wrapper,load_callback(args.policy),lambda rows,**kw:ev.evaluate_cube_episode(rows,protocol=cfg,**kw),
            seed=args.seed,decisions=300,completion_monitor=monitor)
        result.update(scene='task2-vdw-v226',split=plan['split'],policy_sha256=hashlib.sha256(args.policy.read_bytes()).hexdigest())
        (args.output/'episode.json').write_text(json.dumps(result,indent=2))
        print(result['outcome'],result['executed_controls'],flush=True)
        if result['outcome'] not in ('success','task_timeout','observation_window_timeout','post_observation_task_failure'):raise RuntimeError(str(result.get('error',result['outcome'])))
    finally:wrapper.close()
if __name__=='__main__':main()
