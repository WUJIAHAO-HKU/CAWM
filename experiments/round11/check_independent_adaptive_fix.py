"""Verify the recorded mixed-bank bug no longer rejects valid neighbouring rows."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import sys,json,time,dataclasses,importlib,traceback
import torch
torch.set_num_threads(1)
D=Path(__file__).resolve().parent;S=D.parent/'fixed10-matched-evaluation-v3-measurement-tolerance'
plan=json.loads((S/'jobs/M0-H5-U10/plan.json').read_text());plan['inference_backend']='tensor'
sys.path[:0]=[str(D),plan['package']['path']]
from diagnostic_policy import DiagnosticPolicy
from independent_adaptive_inference_v2 import install
report=dict(scope='Exact recorded public belief and full original neural/physical model',cases=[],actions_executed=0)
def save(phase,**kw):
    (D/'INDEPENDENT_FIX_STATUS.json').write_text(json.dumps(dict(phase=phase,pid=os.getpid(),epoch=time.time(),**kw),indent=2))
    (D/'INDEPENDENT_FIX_REPLAY.json').write_text(json.dumps(report,indent=2))
try:
    policy=DiagnosticPolicy(plan,device='cpu');model=policy.model
    fixture=torch.load(D/'EXACT_GPU_PUBLIC_BELIEF.pt',map_location='cpu',weights_only=True)
    initial=torch.load(S/'jobs/M0-H5-U10/seed2026112101/public-observation-000.pt',map_location='cpu',weights_only=True)
    with torch.no_grad():prototype=model.observe(policy.PublicObservation.from_dict(initial,512),None,initial_velocity_is_known_zero=True)
    # ProcessBelief is a factory-created dataclass, not a module-level name.
    # Create its type through the model's normal API; use only fixture values.
    bc=type(prototype);pc=type(prototype.physical)
    assert {f.name for f in dataclasses.fields(prototype)}==set(fixture['belief'])|{'physical'}
    belief=bc(physical=pc(**fixture['physical']),**fixture['belief'])
    raw=torch.load(S/'jobs/M0-H5-U10/seed2026112101/public-observation-042.pt',map_location='cpu',weights_only=True)
    policy._observability.update(policy.PublicObservation.from_dict(raw,512))
    report['adapter']=install(model.physics,.01)
    for label,B,actions in [('zero_alone',1,torch.zeros(1,1,5)),('zero_with_recorded_neighbours',16,fixture['mixed_actions'][:,:1])]:
        save('evaluating_same_recorded_candidates',case=label);start=time.perf_counter()
        with torch.no_grad():p=model.imagine(belief.repeat_interleave(B),actions,mode='hybrid')
        report['cases'].append(dict(label=label,validity=p.step_validity.cpu().tolist(),position_m=p.object_position_m.cpu().tolist(),wall_s=time.perf_counter()-start,
            adaptive_attempt=model.physics._adaptive_numerical_stats['attempts'][-1]))
        save('case_recorded',case=label)
    one,mixed=report['cases'];assert one['validity']==[[True]]
    assert mixed['validity'][0]==[True]
    assert torch.allclose(torch.tensor(one['position_m'])[0],torch.tensor(mixed['position_m'])[0],rtol=0,atol=1e-9)
    a=mixed['adaptive_attempt'];assert sum(a['coarse_feasible'])>=1 and not all(a['coarse_feasible'])
    assert all((not coarse) or returned[0] for coarse,returned in zip(a['coarse_feasible'],mixed['validity']))
    assert all(coarse or returned[0]==fine for coarse,returned,fine in zip(a['coarse_feasible'],mixed['validity'],a['fine_feasible']))
    save('accepted',accepted_original_coarse_results_retained=True,failed_rows_not_promoted=True,valid_candidates=sum(v[0] for v in mixed['validity']))
except BaseException as error:save('failed',error=repr(error),traceback=traceback.format_exc());raise
