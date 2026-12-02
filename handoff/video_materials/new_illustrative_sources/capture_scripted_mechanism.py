"""Scripted mechanical demonstration. NOT learned policy or benchmark evidence."""
import argparse, importlib.util, json, sys, time, fcntl, subprocess, inspect
from pathlib import Path
import numpy as np

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--transport',action='store_true');a=ap.parse_args()
    out=a.output;out.mkdir(parents=True,exist_ok=False)
    condition=json.loads((a.root/'CONDITION.json').read_text())
    nominal=Path(condition['nominal_plan']);plan=json.loads(nominal.read_text())
    devjob=nominal.parents[1]/'M0-rigid-position-v186-development-H1'
    dev=json.loads((devjob/'plan.json').read_text())
    for k in ('reset_catalogue','reset_contract','episode_seeds','split'):plan[k]=dev[k]
    spec=importlib.util.spec_from_file_location('scripted_mechanics',a.root/'run.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    sys.path.insert(0,str(a.root))
    (out/'DISCLOSURE.json').write_text(json.dumps(dict(
        type='SCRIPTED_PHYSICS_DEMONSTRATION_NOT_MODEL_RESULT',
        learned_policy_used=False,learned_allocator_used=False,
        scene=condition,seed=2026112101,
        script='Qualified approach replay + scripted goal transport + authored opening/shearing/withdrawal',
        simulator_position_used_by_script=True,goal_transport_enabled=a.transport,
        source_model_video_is_not_being_relabelled=True),indent=2))
    lease=open(plan['native_queue_lock'],'a+');fcntl.flock(lease,fcntl.LOCK_EX)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
    if apps.strip():raise RuntimeError('GPU busy; do not interrupt another job')
    if (a.root/'eb-sdk').exists():plan['native_project_root']=str(a.root/'eb-sdk')
    sys.path[:0]=[plan['package']['path'],plan['framework']['path']]
    import diagnostic_policy
    original_import=diagnostic_policy.import_file
    def traced_import(*args,**kwargs):
        mod=original_import(*args,**kwargs)
        if hasattr(mod,'NativeBridge'):
            close=mod.NativeBridge.close
            def traced_close(self):
                if sys.exc_info()[0] is not None:
                    import traceback
                    (out/'startup_exception.txt').write_text(traceback.format_exc())
                return close(self)
            mod.NativeBridge.close=traced_close
        return mod
    diagnostic_policy.import_file=traced_import
    b=module.initialize(plan,condition,out)
    import torch
    frames=out/'frames';frames.mkdir()
    def numpy(x):
        return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
    def capture(obs,control):
        v=obs if isinstance(obs,dict) else obs.__dict__
        rgb=numpy(v['rgb'])[0]
        if rgb.max()<=1:rgb=rgb*255
        rgb=np.uint8(np.clip(rgb,0,255))
        r=b.last_diagnostic
        record=dict(control=control,time_s=control/10,
            object_position_m=r['object_position_m'],tips=r['finger_tip_positions_m'],
            opening=r['commanded_aperture_m'],support_gap_m=r['support_gap_m'],
            bonds=r.get('persistent_bonds',[]),goal_center=np.asarray(b.goal_center).tolist())
        with (out/'timeline.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        np.savez_compressed(frames/f'{control:03d}.npz',rgb=rgb,
            intrinsic=numpy(v['intrinsic'])[0],camera_to_world=numpy(v['camera_to_world'])[0])
        (out/'PROGRESS.json').write_text(json.dumps(dict(control=control,stage='scripted_mechanical_capture',
            recorded_unix=time.time(),learned_policy=False)))
        print(json.dumps(record),flush=True)
    reset=b.reset;step=b.step
    def recorded_reset(seed):
        obs=reset(seed);capture(obs,0);return obs
    def recorded_step(action):
        obs=step(action);capture(obs,b.control);return obs
    b.reset=recorded_reset;b.step=recorded_step
    try:
        source=inspect.getsource(module.probe)
        anchor="    r=b.last_diagnostic\n    # Start withdrawal"
        assert source.count(anchor)==1
        transport='''    # Authored mechanical illustration: simulator feedback is explicitly allowed here.
    # This controller is not QAWM and is never included in policy success rates.
    for _ in range(30):
        r=b.last_diagnostic
        delta=np.asarray(b.goal_center)[:2]-np.asarray(r['object_position_m'])[:2]
        if np.linalg.norm(delta)<4e-6:break
        a=np.zeros(5);a[:2]=np.clip(delta/40e-6,-.4,.4)
        b.step(a)
    r=b.last_diagnostic
    # Start withdrawal'''
        if a.transport:exec(compile(source.replace(anchor,transport),'<authored_transport_probe>','exec'),module.__dict__)
        module.probe(b,2026112101,devjob,out)
        (out/'CAPTURE_READY.json').write_text(json.dumps(dict(complete=True,controls=b.control,
            scope='scripted mechanical proof, not task-policy performance',
            probe=json.loads((out/'probe.json').read_text())),indent=2))
    finally:b.close()

if __name__=='__main__':main()
