"""Isaac baseline callback adapter and isolated mechanical development probe."""
import argparse,dataclasses,fcntl,importlib.util,json,subprocess,sys,time
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text())
def save(p,v):p.write_text(json.dumps(v,indent=2))
def load_callback(file):
    file=Path(file).resolve()
    sys.path.insert(0,str(file.parent))
    spec=importlib.util.spec_from_file_location('external_baseline',file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    actor=module.make_policy()
    class Baseline:
        def reset(self,seed):
            actor.reset(seed)
        def act(self,obs):
            action,info=actor.act(obs)
            if hasattr(action,'detach'):
                action=action.detach().cpu().tolist()
            action=np.asarray(action,dtype=float)
            if action.shape!=(5,) or not np.isfinite(action).all() or np.max(np.abs(action))>1:
                raise ValueError('Baseline must return a finite normalized action with shape (5,)')
            json.dumps(info,allow_nan=False)
            return action.tolist(),dict(info)
    return Baseline()

def initialize(plan,condition,out):
    sys.path[:0]=[plan['package']['path'],plan['runtime']['path']]
    from diagnostic_policy import verify_file,import_file,verify_source
    verify_source(plan['package'])
    bridge_module=import_file('sticky_isaac_bridge',plan['native_bridge'])
    config=dict(plan,native_scene=condition['native_scene'],_outer_device_lease_held=True,_model_config={})
    b=bridge_module.create_bridge(plan=config,output=out/'native')
    from static_native_properties_v1 import install
    install(b)
    b.env._physics_tick=b._tick
    b.env.cfg=dataclasses.replace(b.env.cfg,physics_rate_contact_audit=False)
    def control(action):
        a=action.detach().cpu().numpy() if hasattr(action,'detach') else np.asarray(action)
        before=b.env.physics_ticks
        row=b.env.step(a)
        assert b.env.physics_ticks-before==60
        b.control+=1
        state=b.geometry.snapshot('stress_control_boundary')
        gap=min(state['actual_outer_CAD_gap_m'])
        row['tool_minimum_surface_gap_m']=gap
        row['finger_contact_counts']=[s['count'] for s in state['native_contact_samples']]
        forces=row['adhesion_audit']['pair_magnitudes_n']
        row['finger_adhesion_forces_n']=[forces['left_finger'],forces['right_finger']]
        b.last_phase=state
        b.last_qa=dict(sample_hz=10,physics_hz=600,passed=bool(gap>=-1e-7 and state['support_plane_gap_m']>=-1e-7))
        row['independent_mesh_geometry_QA']=b.last_qa
        b.last_diagnostic=row
        with (out/'private-physics.jsonl').open('a') as f:
            f.write(json.dumps(dict(control=b.control,position=row['object_position_m'],
                tips=row['finger_tip_positions_m'],opening=row['commanded_aperture_m'],
                bonds=row['persistent_bonds'],gap=row['support_gap_m']))+'\n')
        return b.adapter.observe(b.env)
    b.step=control
    return b

def probe(b,seed,devjob,out):
    obs=b.reset(seed)
    assert b.verify_public_sensor(obs)['passed']
    controls=[json.loads(x)['action'] for x in (devjob/('seed'+str(seed))/'public-policy-calls.jsonl').read_text().splitlines() if 'action' in json.loads(x)]
    # Approach using recorded development actions, then exercise opening and
    # withdrawal independently of policy identity. No diagnostic is fed to a policy.
    for a in controls:
        b.step(a);r=b.last_diagnostic
        if any(x['active'] for x in r['persistent_bonds']) and r['support_gap_m']>22e-6:break
    else:raise RuntimeError('Development motion did not produce an elevated attachment')
    r=b.last_diagnostic
    # Start withdrawal at a supported placement, as in the actual release task.
    for _ in range(15):
        if r['support_gap_m']<1e-6:break
        b.step(np.array([0,0,-.38,0,0]));r=b.last_diagnostic
    if r['support_gap_m']>=1e-6:raise RuntimeError('No supported placement before opening')
    opened=r['commanded_aperture_m'];follow=False;release=False;travel=0.
    lift_window=[]
    for a in [[0,0,0,0,.5]]*4+[[0,0,.45,0,.25]]*8:
        b.step(np.array(a));r=b.last_diagnostic
        free=(r['persistent_bonds'][1]['active'] and r['support_gap_m']>5e-6 and
              np.linalg.norm(np.diff(r['finger_tip_positions_m'],axis=0))>55e-6 and
              r['commanded_aperture_m']-opened>10e-6)
        if free:
            lift_window.append((r['object_position_m'][2],r['finger_tip_positions_m'][1][2]))
        else:lift_window=[]
        if len(lift_window)>=3:
            dz,tip_dz=np.subtract(lift_window[-1],lift_window[-3])
            if dz>10e-6 and tip_dz>10e-6 and abs(dz-tip_dz)<10e-6:
                follow=True;travel=max(travel,float(dz))
    # Lower the particle to support and then apply lateral motion/opening.
    for _ in range(16):
        if r['support_gap_m']<.5e-6:break
        b.step(np.array([0,0,-.4,0,0]));r=b.last_diagnostic
    for a in [[.85,0,-.14,0,.55]]*5+[[-.85,0,-.05,0,.55]]*5+[[.85,0,0,0,.55]]*5:
        b.step(np.array(a));r=b.last_diagnostic
        if not any(x['active'] for x in r['persistent_bonds']) and any(x['broken'] for x in r['persistent_bonds']):
            release=True
            break
    support=[]
    for a in [[0,0,.9,0,.7]]*10+[[0,0,0,0,0]]*10:
        b.step(np.array(a));r=b.last_diagnostic
        detached=not any(x['active'] for x in r['persistent_bonds']) and any(x['broken'] for x in r['persistent_bonds'])
        release=release or detached
        support.append((abs(r['support_gap_m'])<1e-6 and detached,np.array(r['object_position_m'])))
    window=support[-10:]
    drift=max(np.linalg.norm(p-window[0][1]) for ok,p in window)
    retained=all(ok for ok,p in window) and drift<=2e-6
    result=dict(scope='mechanical_development_diagnostic',seed=seed,follow_after_open=follow,
                follow_lift_um=travel*1e6,detachment_observed=release,retained_on_support_1s=bool(retained),
                last_second_drift_um=float(drift)*1e6,
                passed=bool(follow and release and retained))
    save(out/'probe.json',result)
    if not result['passed']:raise RuntimeError('Mechanical probe incomplete: '+repr(result))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--probe',action='store_true')
    mode.add_argument('--policy',type=Path)
    ap.add_argument('--seed',required=True,type=int)
    ap.add_argument('--development',action='store_true')
    ap.add_argument('--output',required=True,type=Path)
    args=ap.parse_args()
    condition=read(D/'CONDITION.json');nominal=Path(condition['nominal_plan'])
    devjob=nominal.parents[1]/'M0-rigid-position-v186-development-H1'
    plan=read(nominal);dev=read(devjob/'plan.json')
    if args.probe or args.development:
        for k in ('reset_catalogue','reset_contract','episode_seeds','split'):plan[k]=dev[k]
    if args.seed not in plan['episode_seeds']:raise ValueError('Seed outside selected reset catalogue')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    save(out/'condition.json',dict(**condition,probe=args.probe,seed=args.seed,split=plan['split']))
    with open(plan['native_queue_lock'],'a+') as lease:
        print('Waiting for exclusive Isaac GPU lease',flush=True)
        while True:
            fcntl.flock(lease,fcntl.LOCK_EX)
            apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
            if not apps.strip():break
            fcntl.flock(lease,fcntl.LOCK_UN);time.sleep(5)
        b=initialize(plan,condition,out)
        try:
            if args.probe:probe(b,args.seed,devjob,out);return
            from diagnostic_policy import import_file,verify_file
            from public_completion_monitor_v126 import PublicCompletionMonitor,CompletionSettings
            from episode_runner_public_stop_v126 import run_episode
            endpoint=import_file('sticky_endpoint',plan['endpoint_evaluator'])
            settings=read(verify_file(plan['public_completion_contract']))['public_monitor_settings']
            monitor=PublicCompletionMonitor(verify_file(plan['declared_robot_CAD']),CompletionSettings(**settings))
            cfg=endpoint.CubeEndpointProtocol(**plan['endpoint_protocol'])
            def score(rows,termination=None,**context):
                return endpoint.evaluate_cube_episode(rows,protocol=cfg,termination=termination,**context)
            policy=load_callback(args.policy)
            result=run_episode(b,policy,score,seed=args.seed,decisions=300,completion_monitor=monitor)
            save(out/'episode.json',result)
        finally:b.close()
if __name__=='__main__':main()

