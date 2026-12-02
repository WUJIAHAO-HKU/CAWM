"""CPU-only replay of real first-failure public-model states."""
from pathlib import Path
import sys,json,time,torch,traceback
ROOT=Path(__file__).resolve().parent.parent
I=ROOT/'inputs';OUT=ROOT/'baseline-replay-v2';OUT.mkdir(exist_ok=False)
S=ROOT.parent.parent;torch.set_num_threads(2)
sys.path[:0]=[str(I/'source'),str(I/'runtime'),str(S/'source-v4-kernel5')]
from full_model import restore_full_model
from fast_predictor import AcceleratedCAD
from continuous_position import BoundedNeedleState

def cpu(x):
    if torch.is_tensor(x):return x.detach().cpu().clone()
    if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
    return x
started=time.time()
try:
    metadata=json.loads((I/'BINDINGS.json').read_text())
    payload=torch.load(I/'checkpoint.pt',map_location='cpu',weights_only=True)
    model=restore_full_model(payload,runtime_path=str(I/'runtime'),runtime_sha256=metadata['runtime_manifest_sha256'],device='cpu',backend='tensor').eval()
    d=torch.load(ROOT/'probe/FIRST_FAILURES.pt',map_location='cpu',weights_only=True)
    results=[]
    with torch.no_grad():
        for index,case in d['first_residual_failures'].items():
            state=BoundedNeedleState(**{k:(v.unsqueeze(0) if torch.is_tensor(v) else v) for k,v in case['input'].items()})
            physics=model.physics
            physics._valid_during_step=torch.ones(1,dtype=torch.bool)
            physics._guard_hit_during_step=torch.zeros(1,dtype=torch.bool)
            physics._core=None;physics._repair_core=None;physics._vertex_cache=None;physics._contact_cache=None
            attraction=case['contacts']['attraction_impulse_world_Ns'].unsqueeze(0)
            result=AcceleratedCAD._velocity_solve(physics,state,case['dt'],attraction)
            record=dict(index=index,row=case['row'],microstep=case['microstep'],pressure=cpu(physics.last_pressure_audit),
                completion=cpu(physics.last_normal_completion_audit),contact=cpu(physics.last_contact_solution_live))
            results.append(record)
            summary=dict(index=index,row=case['row'],microstep=case['microstep'],
                feasible=bool(record['pressure']['feasible']),flags=record['pressure']['constraint_flags'].tolist())
            if record['completion'] is not None:
                summary['completion']={k:v.tolist() if torch.is_tensor(v) else v for k,v in record['completion'].items() if k in ['qp_valid','pressure_valid','original_constraints_feasible','energy_valid','normal_energy_minus_boundary_work_per_mass','normal_energy_roundoff_bound_per_mass','valid']}
            print(json.dumps(summary),flush=True)
    torch.save(results,OUT/'REPLAY_RESULTS.pt')
    (OUT/'status.json').write_text(json.dumps(dict(phase='complete',elapsed_s=time.time()-started,cases=len(results),optimizer_updates=0,CPU_only=True),indent=2))
except BaseException as error:
    (OUT/'status.json').write_text(json.dumps(dict(phase='failed',error=repr(error),traceback=traceback.format_exc()),indent=2));raise
