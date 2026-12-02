"""Two identical full K16 plans: SI-aware numerical check and warm executor cost."""
import cProfile
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pstats
import subprocess
import sys
import time
import traceback

R=Path(__file__).resolve().parent.parent
ROOT=R/'compiled-development-v2'
OUT=ROOT/'benchmark'
OUT.mkdir(exist_ok=False)
status=dict(phase='queued',PID=os.getpid(),formal_SR=None,optimizer_updates=0)
def save(**values):
    status.update(values,epoch=time.time());p=OUT/'status.json';q=p.with_suffix('.tmp')
    q.write_text(json.dumps(status,indent=2));q.replace(p)
save()
try:
    plan=json.loads((ROOT/'benchmark-plan.json').read_text())
    with Path(plan['native_queue_lock']).open('a+') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        deadline=time.time()+6*3600
        while time.time()<deadline:
            apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
            if not any(row.split(',')[0].strip()==uuid for row in apps.splitlines()):break
            save(phase='awaiting_target_GPU_idle');time.sleep(5)
        else:raise RuntimeError('Target GPU not free; no other process interrupted')
        os.environ.update(CUDA_VISIBLE_DEVICES='0',TORCHINDUCTOR_COMPILE_THREADS='2')
        sys.path.insert(0,plan['development_source']['path'])
        import torch
        torch.set_num_threads(2)
        from diagnostic_policy import DiagnosticPolicy
        policy=DiagnosticPolicy(plan,device='cuda:0')
        reference=json.loads((ROOT/'reference-first-policy-call.json').read_text())
        observation_path=R/'task2-K16-seed202610901-v1/public-observation-000.pt'
        observation=torch.load(observation_path,map_location='cpu',weights_only=True)
        results=[]
        for repeat in range(2):
            policy.reset(202610901)
            save(phase='cold_plan' if repeat==0 else 'same_input_warm_executor_plan',completed_calls=results)
            profile=cProfile.Profile() if repeat else None
            if profile:profile.enable()
            action,record=policy.act(observation)
            if profile:
                profile.disable()
                with (OUT/'warm-python-profile.txt').open('w') as stream:
                    pstats.Stats(profile,stream=stream).sort_stats('cumtime').print_stats(35)
            actual=action.detach().cpu()
            expected=torch.tensor(reference['action'])
            difference=float((actual-expected).abs().max())
            feasible=record['planner']['iterations'][0]['feasible']
            expected_feasible=reference['record']['planner']['iterations'][0]['feasible']
            agreement=bool(difference<=5e-6 and feasible==expected_feasible)
            results.append(dict(repeat=repeat,action=actual.tolist(),max_reference_action_difference=difference,
                candidate_feasibility_equal=feasible==expected_feasible,agreement=agreement,
                timing=record['timing'],physics_backend=record['planner']['physics_optimization']))
            if not agreement:
                raise RuntimeError('Full-plan agreement rejected; do not adopt for native control')
        save(phase='complete',calls=results,parameters=policy.parameter_inventory,
            hardware=dict(GPU=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,
                          GPU_UUID=uuid,exclusive_target_GPU_preflight=True),
            scope='Same registered development input/seed, reset prior each time; cold vs warm compiled executor, not steady closed-loop latency',
            neural_architecture_changed=False,planning_budget_changed=False)
except BaseException as error:
    save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
