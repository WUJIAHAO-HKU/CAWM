"""Development-only replay on an independent GPU. No optimizer or Isaac task scores."""
import fcntl,json,os,sys,time,subprocess
from pathlib import Path
from prepare import D,S

def main():
    lease=open('/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock','a+')
    fcntl.flock(lease,fcntl.LOCK_EX)
    if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
        raise RuntimeError('GPU occupied')
    import torch
    torch.set_num_threads(1)
    v=json.loads((D/'REPLAY_BINDINGS.json').read_text())
    sys.path.insert(0,v['package']['path'])
    from diagnostic_policy import DiagnosticPolicy,verify_source
    verify_source(v['package'])
    policy=DiagnosticPolicy(v,device='cuda:0')
    executor=policy.planner._joint_allocator
    # Offline development frames use an independent planning RNG. No registered
    # simulator trial or formal reset is consumed by this replay.
    policy.belief=None;policy.planner.reset();policy.generator.manual_seed(715)
    model=policy.model
    root=S/'jobs/M0-rigid-position-v186-development-H1/seed2026112101'
    from transport_horizon_allocator_v140 import choose,HorizonSettings
    def emit(x):
        with (D/'REPLAY.jsonl').open('a') as f:f.write(json.dumps(x,allow_nan=False)+'\n')
        print(x,flush=True)
    emit(dict(stage='loaded',layers=len(executor.layers),weights=v['checkpoint']['sha256']))
    selected=set()
    with torch.no_grad():
        for i in range(55):
            values=torch.load(root/('public-observation-%03d.pt'%i),weights_only=True,map_location='cpu')
            obs=policy.PublicObservation.from_dict({k:x.cuda() for k,x in values.items()},model.cfg.image_size)
            policy._observability.update(obs)
            policy.belief=model.observe(obs,policy.belief,initial_velocity_is_known_zero=bool(i==0 and v.get('declared_stationary_reset_prior')))
            b=policy.belief
            gaps,_,_=model.physics.gaps_and_normals(b.physical)
            xy=(b.physical.object_position_m[:,:2]-b.goal_position_m[:,:2]).norm(dim=-1)
            h=choose(gaps,xy,HorizonSettings())
            path='W8A8' if h==3 else ('FP32' if float(xy[0])<=25e-6 else 'FP16')
            if path in selected or not b.geometry_valid.all() or not b.velocity_valid.all():continue
            started=time.monotonic()
            try:
                action,record=policy.planner.plan(b,generator=policy.generator)
            except Exception as error:
                record=getattr(error,'record',None)
                if not isinstance(record,dict):raise
                action=None
            torch.cuda.synchronize()
            info=record['budget_allocation']
            assert executor.profile=='FP32' and info['selected_budget']==record['budget']
            emit(dict(stage='actual_MPPI',frame=i,budget=record['budget'],calls=info['low_precision_linear_calls'],
                      outcome=record.get('outcome'),action=None if action is None else action.tolist(),seconds=time.monotonic()-started))
            selected.add(path)
            if path=='W8A8':
                score_fn=sys.modules[policy.planner.__class__.__mro__[1].__module__].trajectory_scores
                bank=torch.rand((8,3,5),device='cuda',generator=torch.Generator(device='cuda').manual_seed(45))*.4-.2
                reports={}
                from dataclasses import replace
                for name in ('FP32','FP16','W8A8'):
                    executor.select(model,name);t=time.monotonic()
                    pred=model.imagine(b.repeat_interleave(8),bank,mode=policy.planner.mode)
                    budget=replace(policy.planner.budget,profile=name,candidates=8,horizon=3)
                    scores,valid=score_fn(pred,budget);torch.cuda.synchronize()
                    reports[name]=dict(valid=valid.tolist(),scores=[float(x) if torch.isfinite(x) else None for x in scores],
                                       seconds=time.monotonic()-t)
                executor.select(model,'FP32');emit(dict(stage='paired_bank',frame=i,bank=reports))
            if len(selected)==3:break
        emit(dict(stage='done',selected=sorted(selected)))
if __name__=='__main__':main()

