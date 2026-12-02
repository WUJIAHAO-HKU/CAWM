"""Offline candidate-score intervention only; no NN forward or task action."""
from pathlib import Path
import json,sys,time,torch
torch.set_num_threads(1)
F=Path(__file__).parent;S=F.parent
sys.path.insert(0,str(S/'package-transport-budget-v140'))
from correlated_mppi_candidate import corrected_update
T=S/'jobs/M0-transport-budget-v140-development-H10/seed2026112101/model-visualization'
def extent(q):
 q=q/q.norm(dim=-1,keepdim=True).clamp_min(1e-12);w,x,y,z=q.unbind(-1)
 return torch.stack((2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),-1).abs().sum(-1)*25e-6
rows=[]
for file in sorted(T.glob('model-*.pt'))[:8]:
 d=torch.load(file,map_location='cpu',weights_only=True);planner=(d.get('planner_record') or {}).get('planner',{})
 if not planner.get('iterations') or planner.get('feasibility_backtracking'):continue
 bank=planner['iterations'][-1];a=torch.tensor(bank['proposals']);score=torch.tensor(bank['scores']);valid=torch.tensor(bank['feasible'])
 rollouts=[r for r in d['rollouts'] if r['actions'].shape==a.shape and torch.allclose(r['actions'],a,atol=1e-7,rtol=0)]
 if not rollouts or len(rollouts[-1]['states'])!=a.shape[1]:continue
 pred=rollouts[-1];initial=d['belief']['physical'];goal=d['belief']['goal_position_m'];cost=[];heights=[]
 for k in range(a.shape[1]):
  state=initial if k==0 else pred['states'][k-1]
  height=(state['object_position_m'][:,2]-state['support_plane_z_m'].reshape(-1)-extent(state['object_quaternion_wxyz'])).clamp_min(0)
  xy=(state['object_position_m'][:,:2]-goal[:,:2]).norm(dim=-1)
  heights.append(height)
  cost.append(10*torch.tanh(height/5e-6)*(1-torch.exp(-xy/25e-6))*a[:,k,4].clamp_min(0).square()*(.99**k))
 penalty=torch.stack(cost,1).sum(1);base=score+penalty
 def mean(s):
  scale=s[valid].std(unbiased=False);temperature=float(scale) if float(scale)>1e-6 else 1.
  return corrected_update(a,s,valid,temperature,nominal=.05*a[0],noise_std=.35,rho=.8)[0][0]
 current=mean(score);without=mean(base);actual=torch.tensor(planner['first_action'])
 row=dict(control=d['control'],actual=actual.tolist(),reconstructed_current=current.tolist(),without_retention_cost=without.tolist(),
  reconstruction_error=float((actual-current).abs().max()),discounted_penalty_mean=float(penalty[valid].mean()),
  predicted_height_minmax_um=[float(torch.cat(heights).min()*1e6),float(torch.cat(heights).max()*1e6)])
 rows.append(row)
out=dict(epoch=time.time(),scope='CPU offline candidate-score diagnostic; no NN forward/no action/no success result',rows=rows)
(F/'RETENTION_INFLUENCE.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
