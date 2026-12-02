"""Real full-checkpoint prefix-pruning replay, with no environment/actions."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
import json,sys,time,traceback
import torch
torch.set_num_threads(1)
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D/'package')]
from diagnostic_policy import DiagnosticPolicy
from infeasible_prefix_pruning_v1 import install_model,install_scores
plan=json.loads((D/'jobs/M0-H1/plan.json').read_text());plan['inference_backend']='tensor'
policy=DiagnosticPolicy(plan,device='cpu');model=policy.model
history=D.parent/'fixed10-matched-evaluation-v2-reprojection10px/jobs/M0-H1-U10/seed2026112101'
calls=[json.loads(x) for x in (history/'public-policy-calls.jsonl').read_text().splitlines()]
references=[]
for name in ['NUMERICAL_LADDER_REPLAY.json','NUMERICAL_LADDER53_REPLAY.json']:
    references+=json.loads((D/name).read_text())['rows']
report=dict(scope='CPU full1098888-parameter checkpoint recorded public-history comparison',actions_executed=0,rows=[])
status=D/'PREFIX_PRUNING_STATUS.json'
def save(phase,**kw):
    status.write_text(json.dumps(dict(phase=phase,pid=os.getpid(),epoch=time.time(),**kw),indent=2))
    (D/'PREFIX_PRUNING_REPLAY.json').write_text(json.dumps(report,indent=2))
previous=None
try:
    policy.reset(2026112101)
    for path in sorted(history.glob('public-observation-*.pt')):
        frame=int(path.stem.split('-')[-1]);save('causal_RGB_history',frame=frame)
        o=policy.PublicObservation.from_dict(torch.load(path,map_location='cpu',weights_only=True),512)
        policy._observability.update(o)
        with torch.no_grad():b=model.observe(o,previous,initial_velocity_is_known_zero=previous is None)
        previous=b
        if frame not in [31,53]:continue
        if frame==31:
            report['installation']=install_model(model);install_scores(policy.planner)
        action=torch.tensor(calls[frame]['record']['planner']['iterations'][0]['proposals'])
        H=1 if frame==31 else 5
        save('full_model_comparison',frame=frame,requested_horizon=H)
        start=time.perf_counter()
        with torch.no_grad():prediction=type(model).imagine(model,b.repeat_interleave(16),action[:,:H],mode='hybrid')
        elapsed=time.perf_counter()-start
        # The old adaptive integration returns the0.5ms result after failed
        # 10ms input. Both reference cases were recorded with the exact model.
        dt=.01 if frame==31 else .0005
        reference=next(x['case'] for x in references if x['frame']==frame and x['case']['substep_s']==dt)
        expected=torch.tensor(reference['positions_m'])[:,0]
        actual=prediction.object_position_m[:,0].cpu()
        delta=float((actual-expected).abs().max())
        assert delta<1e-10,(frame,delta)
        assert prediction.step_validity[:,0].cpu().tolist()==[v[0] for v in reference['valid']]
        if frame==31:
            assert not prediction.pruned_all_prefix_invalid and bool(prediction.feasible.all())
        else:
            assert prediction.pruned_all_prefix_invalid and len(prediction.states)==1 and not bool(prediction.feasible.any())
            module=next(sys.modules[cls.__module__] for cls in type(policy.planner).__mro__ if cls.__module__ in sys.modules and hasattr(sys.modules[cls.__module__],'trajectory_scores'))
            scores,valid=module.trajectory_scores(prediction,policy.planner.budget)
            assert not bool(valid.any()) and bool(torch.isneginf(scores).all())
        report['rows'].append(dict(frame=frame,requested_horizon=H,actual_predicted_controls=len(prediction.states),
                                  pruning=prediction.pruned_all_prefix_invalid,max_position_delta_m=delta,
                                  all_first_control_valid=bool(prediction.step_validity[:,0].all()),wall_s=elapsed,
                                  actual_microsteps_total=model.physics._adaptive_numerical_stats['actual_microsteps_including_retries']))
        if frame==53:break
    save('accepted',all_compared_physical_states_and_flags_equal=True,no_uncomputed_future_states_returned=True)
except BaseException as error:
    save('failed',error=repr(error),traceback=traceback.format_exc());raise
