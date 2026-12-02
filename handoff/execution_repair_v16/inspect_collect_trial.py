"""One matched real Isaac trial. Private state is used ONLY for offline return labels."""
import argparse
from dataclasses import replace
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
import numpy as np
import torch
from prepare import D, S
from qualify_export import create_policy
from learned_allocator import features


class ResidentMonitor:
    def __init__(self):
        self.peak=0;self.stopped=threading.Event()
    def sample(self):
        output=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory',
                                        '--format=csv,noheader,nounits'],text=True)
        for line in output.splitlines():
            pid, memory=[x.strip() for x in line.split(',')]
            if pid==str(os.getpid()): self.peak=max(self.peak,int(memory)*2**20)
    def run(self):
        while not self.stopped.wait(.5):self.sample()
    def start(self):
        self.sample();self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
    def close(self):
        self.stopped.set();self.thread.join();self.sample()


def initialize(plan, out):
    sys.path[:0]=[plan['package']['path'],plan['runtime']['path'],plan['framework']['path']]
    from diagnostic_policy import import_file
    module=import_file('utility_isaac_bridge',plan['native_bridge'])
    close=module.NativeBridge.close
    def traced_close(self):
        if sys.exc_info()[0] is not None:
            (out/'startup_exception.txt').write_text(traceback.format_exc())
        return close(self)
    module.NativeBridge.close=traced_close
    config=dict(plan,_outer_device_lease_held=True,_model_config={},
                native_project_root=str(S.parent/'task2-baseline-sticky-v1/eb-sdk'))
    bridge=module.create_bridge(plan=config,output=out/'native')
    from static_native_properties_v1 import install
    install(bridge)
    bridge.env._physics_tick=bridge._tick
    bridge.env.cfg=replace(bridge.env.cfg,physics_rate_contact_audit=False)
    # Same physical integrator, 60 actual substeps/control, nominal adhesion.
    # Boundary geometry is logged; this utility pilot is not a formal SR trial.
    def step(action):
        value=action.detach().cpu().numpy() if hasattr(action,'detach') else np.asarray(action)
        before=bridge.env.physics_ticks
        row=bridge.env.step(value)
        assert bridge.env.physics_ticks-before==60
        bridge.control+=1
        state=bridge.geometry.snapshot('utility_trial_boundary')
        bridge.last_phase=state;bridge.last_diagnostic=row
        bridge.last_qa=dict(passed=bool(min(state['actual_outer_CAD_gap_m'])>=-1e-7 and state['support_plane_gap_m']>=-1e-7))
        return bridge.adapter.observe(bridge.env)
    bridge.step=step
    return bridge


def potential(bridge):
    row=bridge.last_diagnostic
    pos=np.asarray(row['object_position_m'])
    gap=max(0.,float(row['support_gap_m']))
    xy=float(np.linalg.norm(pos[:2]-bridge.goal_center[:2]))
    # Actual physical task progress, never a world-model prediction. Lift is
    # useful away from the target, and support is useful near the target.
    proximity=float(np.exp(-(xy/20e-6)**2))
    return (-xy/150e-6 + .2*min(gap/25e-6,1.)*(1-proximity)
            + proximity*np.exp(-gap/5e-6))


def initial_state(bridge):
    r=bridge.last_diagnostic
    return list(r['object_position_m'])+np.asarray(r['finger_tip_positions_m']).reshape(-1).tolist()+[float(r['commanded_aperture_m'])]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--prefix',type=int,required=True);ap.add_argument('--config',required=True)
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    manifest=json.loads((D/'TRIAL_MANIFEST.json').read_text())
    config=next(c for c in manifest['catalogue'] if c['id']==args.config)
    if args.seed not in manifest['fit_seeds']+manifest['validation_seeds']:
        raise ValueError('Not a registered development seed')
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    lease=open('/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock','a+')
    fcntl.flock(lease,fcntl.LOCK_EX)
    if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
        raise RuntimeError('GPU occupied')
    torch.set_num_threads(1)
    plan=json.loads((D/'PLAN.json').read_text())
    dev=json.loads((S/'jobs/M0-rigid-position-v186-development-H1/plan.json').read_text())
    for k in ('reset_catalogue','reset_contract','episode_seeds','split'):plan[k]=dev[k]
    bridge=initialize(plan,out)
    result=dict(label_source='matched_simulator_execution_return',split='development',seed=args.seed,
                prefix=args.prefix,group=f'{args.seed}:{args.prefix}',configuration=config,
                qat_sha256=manifest['qat_sha256'],window_controls=manifest['window_controls'],
                completed=False,formal_results_eligible=False)
    monitor=ResidentMonitor()
    try:
        policy, executor, receipt=create_policy()
        policy.plan.update({k:dev[k] for k in ('episode_seeds','split')})
        policy.reset(args.seed)
        policy.planner.budget=replace(policy.planner.budget,**{k:config[k] for k in ('profile','horizon','candidates','iterations')}).validate()
        # No budget rules: the collector explicitly tries every catalogue entry.
        observe=bridge.reset(args.seed)
        source=S/'jobs/M0-rigid-position-v186-development-H1/seed2026112101/public-policy-calls.jsonl'
        controls=[r['action'] for r in map(json.loads,source.read_text().splitlines()) if 'action' in r]
        if len(controls)<args.prefix:raise ValueError('Prefix unavailable')
        with torch.no_grad():
            for i, action in enumerate(controls[:args.prefix]):
                values=observe if isinstance(observe,dict) else observe.__dict__
                obs=policy.PublicObservation.from_dict({k:v.cuda() for k,v in values.items()},policy.model.cfg.image_size)
                policy._observability.update(obs)
                policy.belief=policy.model.observe(obs,policy.belief,initial_velocity_is_known_zero=i==0)
                observe=bridge.step(np.array(action))
        policy.planner.reset();policy.generator.manual_seed(args.seed+args.prefix)
        result['initial_state']=initial_state(bridge)
        before=potential(bridge)
        result['initial_potential']=before
        old=policy.planner.plan
        captured=[]
        def plan_call(belief,*,budget=None,generator=None):
            x=features(belief,remaining_seconds=manifest['trial_deadline_seconds'],
                       memory_bytes=manifest['memory_budget_bytes'],recent={})
            captured.append(x.cpu().tolist())
            with executor.profile(config['profile']):
                return old(belief,budget=budget,generator=generator)
        policy.planner.plan=plan_call
        monitor.start()
        timings=[];planned=[];returns=[];actual_actions=[]
        print(json.dumps(dict(stage='trial_start',group=result['group'],configuration=config)),flush=True)
        for i in range(manifest['window_controls']):
            start=time.perf_counter()
            action, info=policy.act(observe)
            torch.cuda.synchronize()
            timings.append(time.perf_counter()-start)
            planned.append(info['timing']['planning_ms']/1000)
            actual_actions.append(action.detach().cpu().tolist() if hasattr(action,'detach') else action)
            observe=bridge.step(action)
            value=potential(bridge);returns.append((.99**i)*(value-before));before=value
            print(json.dumps(dict(stage='executed',control=i+1,seconds=timings[-1],return_delta=returns[-1])),flush=True)
        monitor.close()
        result.update(completed=True,features=captured[0],utility=sum(returns),
                      final_potential=before,call_seconds=timings,planning_seconds=planned,
                      peak_resident_bytes=monitor.peak,actions=actual_actions,
                      qat_export=receipt,final_state=initial_state(bridge))
    except Exception as e:
        result['error']=repr(e)
        raise
    finally:
        if hasattr(monitor,'thread') and monitor.thread.is_alive():monitor.close()
        (out/'result.json').write_text(json.dumps(result,indent=2))
        bridge.close()

if __name__=='__main__':main()
