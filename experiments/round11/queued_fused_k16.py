"""One leased full-model K16 plan using fused, reference-checked small QPs."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

R = Path(__file__).resolve().parent.parent
name=os.environ.get('QAWM_BENCHMARK_NAME','k16-fused-gpu-planning-v3')
if Path(name).name!=name:raise ValueError('Benchmark output must be a local directory name')
out = R/name
out.mkdir(exist_ok=False)
state = dict(phase='queued', PID=os.getpid(), formal_SR=None)


def save(**values):
    state.update(values, epoch=time.time())
    p=out/'status.tmp';p.write_text(json.dumps(state, indent=2)+'\n');p.replace(out/'status.json')


save()
try:
    plan=json.loads((R/'task2-k16-plan.json').read_text())
    with Path(plan['native_queue_lock']).open('a+') as lease:
        deadline=time.time()+6*3600
        fcntl.flock(lease,fcntl.LOCK_EX)
        while time.time()<deadline:
            apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'], text=True)
            if not apps.strip():break
            # Keep our place in the shared queue during context teardown.
            # No other task is terminated or forced out of GPU memory.
            time.sleep(2)
        else:raise RuntimeError('Idle GPU wait expired')
        sys.path[:0]=[str(R/'operations'),plan['development_source']['path']]
        import torch
        torch.set_num_threads(2)
        from diagnostic_policy import DiagnosticPolicy
        from fused_inference_qps import install
        package=DiagnosticPolicy(plan,device='cuda:0')
        score_scaling=[]
        if os.environ.get('QAWM_RETURN_SCALING')=='1':
            from return_scale_mppi import install as install_return_scaling
            score_scaling=install_return_scaling(package.planner)
        events=(out/'solver-events.jsonl').open('w')
        def event(value):
            events.write(json.dumps(value)+'\n');events.flush()
            save(phase=value['phase'], last_solver_event=value)
        stats=install(package.model,event=event)
        package.reset(plan['episode_seeds'][0])
        observation=torch.load(R/'operations/public-observation-000.pt',map_location='cpu',weights_only=True)
        save(phase='complete_model_K16_plan_running', architecture_unchanged=True)
        action,record=package.act(observation)
        save(phase='complete', action=action.cpu().tolist(), record=record, physics_backend=stats,
             predicted_return_scaling=score_scaling,
             parameters=package.parameter_inventory, GPU=torch.cuda.get_device_name(0),
             scope='Isolated complete learned planning; not task success')
        events.close()
except BaseException as error:
    save(phase='failed', error=repr(error), traceback=traceback.format_exc())
    raise
