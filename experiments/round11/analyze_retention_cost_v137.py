"""Prospective development grid on saved actual model candidate predictions."""
from pathlib import Path
import json,torch,time
import sys
F=Path(__file__).parent;S=F.parent;T=S/'jobs/M0-public-stop-recorded-v128-development-H10/seed2026112101'
torch.set_num_threads(1)
sys.path.insert(0,str(S/'package-public-stop-recorded-v128'))
from correlated_mppi_candidate import corrected_update
def extent(q):
    q=q/q.norm(dim=-1,keepdim=True).clamp_min(1e-12);w,x,y,z=q.unbind(-1)
    row=torch.stack((2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),-1)
    return row.abs().sum(-1)*25e-6
rows=[]
for frame in [23,24,25,26,27,28]:
    d=torch.load(T/'model-visualization'/('model-%03d.pt'%frame),map_location='cpu',weights_only=True)
    planner=d['planner_record']['planner'];bank=planner['iterations'][-1]
    actions=torch.tensor(bank['proposals']);scores=torch.tensor(bank['scores']);valid=torch.tensor(bank['feasible'])
    candidates=[r for r in d['rollouts'] if r['actions'].shape==actions.shape and torch.allclose(r['actions'],actions,atol=1e-7,rtol=0)]
    assert candidates
    pred=candidates[-1];initial=d['belief']['physical'];goal=d['belief']['goal_position_m']
    penalty=[]
    for k in range(actions.shape[1]):
        state=initial if k==0 else pred['states'][k-1]
        height=(state['object_position_m'][:,2]-state['support_plane_z_m'].reshape(-1)-extent(state['object_quaternion_wxyz'])).clamp_min(0)
        xy=(state['object_position_m'][:,:2]-goal[:,:2]).norm(dim=-1)
        penalty.append(torch.tanh(height/5e-6)*(1-torch.exp(-xy/25e-6))*actions[:,k,4].clamp_min(0).square()*(.99**k))
    penalty=torch.stack(penalty,1).sum(1)
    result={'control':frame,'actual_opening':planner['first_action'][4],'grid':[]}
    for weight in [0.,10.,30.,100.]:
        adjusted=scores-weight*penalty;ids=torch.argsort(torch.where(valid,adjusted,torch.full_like(adjusted,-float('inf'))),descending=True)[:3]
        scale=adjusted[valid].std(unbiased=False);temperature=float(scale) if float(scale)>1e-6 else 1.
        mean,weights=corrected_update(actions,adjusted,valid,temperature,nominal=.05*actions[0],noise_std=.35,rho=.8)
        result['grid'].append({'weight':weight,'weighted_first_action':mean[0].tolist(),'effective_candidates':float(1/weights.square().sum()),'top':[{'id':int(i),'opening':float(actions[i,0,4]),'adjusted_score':float(adjusted[i]),'base_score':float(scores[i]),'unit_penalty':float(penalty[i])} for i in ids]})
    rows.append(result)
(F/'RETENTION_COST_GRID_V137.json').write_text(json.dumps({'epoch':time.time(),'scope':'Development only; no endpoint or action labels changed','rows':rows},indent=2))
print(json.dumps(rows,indent=2))
