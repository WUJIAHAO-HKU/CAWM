"""Check two public belief histories can share forecast batches without mixing cameras/scores."""
from pathlib import Path
from dataclasses import fields, is_dataclass, replace
import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback
import torch

torch.set_num_threads(1)
F = Path(__file__).resolve().parent
S = F.parent
P = S / 'package-resilient-transport-v147'
sys.path.insert(0, str(P))
from diagnostic_policy import DiagnosticPolicy
from native_output_io import install as resilient_output
resilient_output(F)


def clone(value):
    if torch.is_tensor(value):return value.clone()
    if is_dataclass(value):return replace(value, **{f.name:clone(getattr(value,f.name)) for f in fields(value)})
    if isinstance(value,dict):return {k:clone(v) for k,v in value.items()}
    return value


def concatenate(values):
    if all(v is None for v in values):return None
    if torch.is_tensor(values[0]):return torch.cat(values,0)
    if is_dataclass(values[0]):
        assert all(type(v) is type(values[0]) for v in values)
        return type(values[0])(**{f.name:concatenate([getattr(v,f.name) for v in values]) for f in fields(values[0])})
    raise TypeError('Heterogeneous or unsupported batch field:'+str(type(values[0])))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',choices=['cpu','cuda:0'],required=True)
    args=parser.parse_args();GPU=args.device.startswith('cuda')
    name='GPU_BATCH_QUALIFICATION_V166' if GPU else 'CPU_BATCH_QUALIFICATION_V166'
    output=dict(pid=os.getpid(),phase='starting',device=args.device,cases=[],new_optimizer_updates=0,
                current_actor_or_package_modified=False,independent_test_data_read=False,
                task_success_or_SR_claim=False,standalone_policy_latency_claim=False,
                scope='Forecast batch isolation only; does not implement multi-scene closed-loop evaluation')
    def save(**values):
        output.update(values,epoch=time.time());p=F/(name+'.pending');p.write_text(json.dumps(output,indent=2));p.replace(F/(name+'.json'))
    save()
    plan=json.loads((S/'jobs/M0-resilient-transport-v147-development-H10/plan.json').read_text())
    assert plan['split']=='development'
    lease=None
    if GPU:
        lease=Path(plan['native_queue_lock']).open('a+')
        save(phase='blocking_queue_after_current_trial_and_prior_qualification')
        fcntl.flock(lease,fcntl.LOCK_EX)
        deadline=time.time()+90
        while subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=15).strip():
            if time.time()>deadline:raise TimeoutError('Device not idle after exclusive lease acquisition')
            time.sleep(2)
    signal.alarm(1200)
    policy=DiagnosticPolicy(plan if GPU else dict(plan,inference_backend='tensor'),device=args.device)
    model=policy.model
    from continuous_position import BoundedNeedleState
    from estimated_contact_geometry_v12 import calibrated_type
    from world_prior_observer import _process_type
    def digest():
        h=hashlib.sha256()
        for n,p in model.named_parameters():h.update(n.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    before=digest();rng=policy.generator.get_state().clone()
    def device(value):
        if torch.is_tensor(value):return value.to(args.device)
        if isinstance(value,dict):return {k:device(v) for k,v in value.items()}
        return value
    def restore(control,K):
        sample=torch.load(S/'observer-replay-v157'/('public-belief-%03d.pt'%control),map_location='cpu',weights_only=True)
        data=device(sample['belief']);physical=data.pop('physical')
        cls=calibrated_type(BoundedNeedleState) if 'estimated_finger_gap_bias_m' in physical else BoundedNeedleState
        data['physical']=cls(**physical);belief=_process_type()(**data).repeat_interleave(K)
        public=device(sample['public_observation']);public={k:v.repeat_interleave(K,0) for k,v in public.items()}
        observation=policy.PublicObservation.from_dict(public,model.cfg.image_size)
        source=S/'jobs/M0-resilient-transport-v147-development-H10/seed2026112102/model-visualization'/('model-%03d.pt'%control)
        saved=torch.load(source,map_location='cpu',weights_only=True)
        bank=saved['planner_record']['planner']['iterations'][-1]['proposals']
        actions=torch.tensor(bank,device=args.device,dtype=belief.hidden.dtype)[:K]
        return belief,observation,actions
    module=next(sys.modules[c.__module__] for c in type(policy.planner).__mro__ if c.__module__ in sys.modules and hasattr(sys.modules[c.__module__],'trajectory_scores'))
    K=16 if GPU else 1
    cases=[(55,65,1),(55,65,3),(65,70,5)] if GPU else [(55,65,1)]
    tolerances=dict(object_position_m=1e-8,object_velocity_m_s=1e-7,object_quaternion_wxyz=1e-5,
                    object_angular_velocity_rad_s=1e-4,contact_probability=1e-5,event_logits=1e-5,reward=1e-5,
                    uncertainty=1e-8,residual_impulse=1e-18)
    for left,right,H in cases:
        save(phase='comparing_two_histories',controls=[left,right],K=K,H=H)
        b1,o1,a1=restore(left,K);b2,o2,a2=restore(right,K)
        a1=a1[:,:H];a2=a2[:,:H]
        assert not torch.equal(o1.camera_to_world,o2.camera_to_world),'Exercise distinct wrist camera poses'
        budget=replace(policy.planner.budget,horizon=H,candidates=K)
        def run(belief,observation,actions):
            policy._observability.update(observation)
            if GPU:torch.cuda.synchronize()
            start=time.monotonic()
            with torch.no_grad():pred=model.imagine(clone(belief),actions,mode='hybrid');scores,valid=module.trajectory_scores(pred,budget)
            if GPU:torch.cuda.synchronize()
            return pred,scores,valid,time.monotonic()-start
        p1,s1,v1,t1=run(b1,o1,a1);p2,s2,v2,t2=run(b2,o2,a2)
        batch=concatenate([b1,b2]);observations=concatenate([o1,o2]);actions=torch.cat((a1,a2),0)
        pb,sb,vb,tb=run(batch,observations,actions)
        row=dict(controls=[left,right],H=H,candidates_per_history=K,total_candidate_batch=2*K,
                 same_model_weights=True,distinct_camera_calibrations=True,
                 serial_forecast_s=[t1,t2],batch_forecast_s=tb,cold_and_warm_not_separated=True,
                 integration_throughput_speedup_not_claimed=True,groups=[])
        output['cases'].append(row)
        accepted=True
        for i,(prior,score,valid,bank) in enumerate([(p1,s1,v1,a1),(p2,s2,v2,a2)]):
            sl=slice(i*K,(i+1)*K);same_valid=torch.equal(valid,vb[sl]);errors={}
            for key,tolerance in tolerances.items():
                a=getattr(prior,key);b=getattr(pb,key)[sl]
                steps=min(a.shape[1],b.shape[1])
                error=float((a[valid,:steps]-b[valid,:steps]).abs().max()) if bool(valid.any()) else 0.
                errors[key]=dict(error=error,allowed=tolerance,passed=error<=tolerance)
            score_error=float((score[valid]-sb[sl][valid]).abs().max()) if bool(valid.any()) else 0.
            action_error=None
            if same_valid and bool(valid.any()):
                # Normalize and update EACH history independently: never pool
                # returns, feasible masks or MPPI weights between environments.
                with torch.no_grad():
                    ma,_=module.mppi_update(bank,score,valid,budget.temperature,nominal=bank[0],noise_std=budget.noise_std)
                    mb,_=module.mppi_update(bank,sb[sl],vb[sl],budget.temperature,nominal=bank[0],noise_std=budget.noise_std)
                action_error=float((ma[0]-mb[0]).abs().max())
            passed=same_valid and all(v['passed'] for v in errors.values()) and score_error<=1e-4 and (action_error is None or action_error<=5e-6)
            row['groups'].append(dict(history=i,valid_count=int(valid.sum()),validity_equal=same_valid,
                                      tensor_errors=errors,score_error=score_error,first_action_error=action_error,passed=passed))
            accepted &= passed
        row['passed']=accepted;save()
        if not accepted:save(phase='batch_candidate_not_admitted');return 2
    assert digest()==before and torch.equal(policy.generator.get_state(),rng)
    save(phase='forecast_batch_checks_passed',NN_weights_unchanged=True,NN_weights_sha256=before,
         sampler_state_unchanged=True,logical_parameters=sum(p.numel() for p in model.parameters()),
         peak_allocated_bytes=torch.cuda.max_memory_allocated() if GPU else None,
         full_multi_environment_driver_still_required=True)
    return 0


if __name__=='__main__':
    try:
        signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Bounded batch qualification expired')))
        signal.alarm(7*3600+1200)
        sys.exit(main())
    except BaseException as error:
        if not isinstance(error,SystemExit):
            (F/'BATCH_QUALIFICATION_ERROR_V166.json').write_text(json.dumps(dict(error=repr(error),traceback=traceback.format_exc(),epoch=time.time()),indent=2))
        raise
