"""Replay a whole recorded contact transition with a real three-row fine retry."""
from dataclasses import fields, make_dataclass
from pathlib import Path
import json,sys,time,torch
from prepare import D,read
def main():
    mode=sys.argv[1]
    prepared=read(D/'PREPARED.json')
    plan=read(Path(prepared['plan']['path']))
    sys.path.insert(0,plan['package']['path'])
    from diagnostic_policy import DiagnosticPolicy,verify_source
    verify_source(plan['package'])
    torch.manual_seed(193)
    torch.set_num_threads(1)
    policy=DiagnosticPolicy(plan,device='cuda:0')
    model=policy.model
    stats=policy.graph_budget_stats
    if mode=='eager':
        stats['pressure_closed']=True
    from cad_needle_physics import NeedlePhysicalState
    case=torch.load(D/'retry_cases.pt',map_location='cpu',weights_only=True)[1]
    action=case['actions'].cuda()
    data={k:(v.cuda().repeat_interleave(len(action),0) if len(v)==1 else v.cuda())
          for k,v in case['physical'].items()}
    names={f.name for f in fields(NeedlePhysicalState)}
    state_type=make_dataclass('RecordedState',[(k,torch.Tensor,None) for k in data if k not in names],bases=(NeedlePhysicalState,))
    state=state_type(**data)
    hidden=case['hidden'].cuda().expand(len(action),-1)
    nodes=case['nodes'].cuda().expand(len(action),-1,-1)
    with torch.no_grad():
        h=model.imagination(torch.cat((hidden,nodes[:,0],action),-1),hidden)
        context=torch.cat((h,nodes[:,0]),-1)
        def residual(live,dt):
            return model.predict_control_residual(context,action,live,dt)
        result,used=model.physics.step(state,action,residual)
        torch.cuda.synchronize()
    output={f.name:getattr(result,f.name).cpu().tolist() for f in fields(result) if torch.is_tensor(getattr(result,f.name))}
    adaptive=model.physics._adaptive_numerical_stats
    assert adaptive['retries'] and adaptive['refined_rows'] and stats['eager_rare']
    assert stats['captures']<=stats['max_graphs'] and (mode!='eager' or stats['captures']==0)
    report=dict(case=case['id'],output=output,impulses=used.cpu().tolist(),flags=model.physics.last_physics_feasible.cpu().tolist(),
                stats=stats,adaptive=adaptive,peak_reserved=torch.cuda.max_memory_reserved(),
                weights=plan['checkpoint'],optimizer_updates=0)
    (D/(mode+'.json')).write_text(json.dumps(report))
    print(json.dumps(dict(mode=mode,stats=stats,retries=adaptive['retries'])),flush=True)
if __name__=='__main__':main()
