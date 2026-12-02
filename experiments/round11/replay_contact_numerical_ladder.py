"""Compare numerical retries on recorded public observations and MPPI samples.

CPU only; no environment connection and no task actions are executed.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
from pathlib import Path
import json, sys, time, traceback, types
import torch
torch.set_num_threads(1)
D = Path(__file__).resolve().parent
sys.path.insert(0, str(D/'package'))
from diagnostic_policy import DiagnosticPolicy
from predictor_substep_candidate import install as resolution

history = D.parent/'fixed10-matched-evaluation-v2-reprojection10px/jobs/M0-H1-U10/seed2026112101'
plan = json.loads((D/'jobs/M0-H1/plan.json').read_text())
plan['inference_backend'] = 'tensor'
policy = DiagnosticPolicy(plan, device='cpu')
model = policy.model
reference = model.physics._adaptive_numerical_reference_step
model.physics.step = types.MethodType(reference, model.physics)
calls = [json.loads(x) for x in (history/'public-policy-calls.jsonl').read_text().splitlines()]
result = dict(scope='CPU recorded public-observation numerical comparison', task_actions_executed=0,
              checkpoint=plan['checkpoint'], all_neural_and_physical_modules_retained=True, rows=[])
status = D/'NUMERICAL_LADDER_STATUS.json'
report = D/'NUMERICAL_LADDER_REPLAY.json'

def save(phase, **extra):
    value = dict(phase=phase, pid=os.getpid(), epoch=time.time(), **extra)
    status.write_text(json.dumps(value, indent=2))
    pending = report.with_suffix('.pending')
    pending.write_text(json.dumps(result, indent=2))
    pending.replace(report)

previous = None
try:
    policy.reset(2026112101)
    for path in sorted(history.glob('public-observation-*.pt')):
        frame = int(path.stem.split('-')[-1])
        save('RGB_history', frame=frame)
        raw = torch.load(path, map_location='cpu', weights_only=True)
        o = policy.PublicObservation.from_dict(raw,512)
        policy._observability.update(o)
        with torch.no_grad():
            belief = model.observe(o,previous,initial_velocity_is_known_zero=previous is None)
        previous = belief
        if frame not in [31,49]:
            continue
        proposal = torch.tensor(calls[frame]['record']['planner']['iterations'][0]['proposals'])[:,:1]
        cases = []
        for dt in [.01,.002,.001,.0005]:
            save('same_input_numerical_comparison',frame=frame,substep_s=dt)
            resolution(model.physics,dt)
            start = time.perf_counter()
            with torch.no_grad():
                prediction = model.imagine(belief.repeat_interleave(len(proposal)),proposal,mode='hybrid')
            cases.append(dict(substep_s=dt,wall_s=time.perf_counter()-start,
                              valid=prediction.feasible.detach().cpu().tolist(),
                              positions_m=prediction.object_position_m.detach().cpu().tolist(),
                              microsteps=model.physics._load_aware_microsteps))
            result['rows'].append(dict(frame=frame,case=cases[-1]));save('case_complete',frame=frame,substep_s=dt)
        if frame == 49:
            break
    save('complete',cases=len(result['rows']))
except BaseException as error:
    save('failed',error=repr(error),traceback=traceback.format_exc())
    raise
