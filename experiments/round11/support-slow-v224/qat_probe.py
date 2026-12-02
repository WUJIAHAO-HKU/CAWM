"""Matched neural-operator probe on the recorded take. Geometry and planning held fixed."""
from pathlib import Path
import json,sys,hashlib
import torch,numpy as np
from types import SimpleNamespace
D=Path(__file__).resolve().parent;V=D
P=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
B=P/'learned-budget-v215';plan=json.loads((P/'jobs/M0-frozen-current-v213-final_test-H10/plan.json').read_text())
for k in ['model_source','runtime','framework','package']:sys.path.insert(0,plan[k]['path'])
sys.path.insert(0,str(B))
from variant_inference_factory_v2 import restore
from qat_export import load_qat,precision_phase
torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
ck=Path(plan['checkpoint']['path']);assert hashlib.sha256(ck.read_bytes()).hexdigest()==plan['checkpoint']['sha256']
model,_=restore(torch.load(ck,map_location='cpu',weights_only=True),runtime_path=plan['runtime']['path'],
 runtime_sha256=plan['runtime']['sha256'],variant_helper_path=plan['ablation_helper']['path'],variant_helper_sha256=plan['ablation_helper']['sha256'],
 expected_variant='M0',device='cuda:0',backend='tensor',allow_observer_migration=plan.get('allow_observer_migration') is True)
policy=SimpleNamespace(model=model,planner=SimpleNamespace(),_static_residual_cache={})
exe,receipt=load_qat(policy,B/'contact178.pt',B/'QAT_BINDING.json')
def fields(d):return d['fields']
def tile(x):return x.to('cuda:0').expand(16,*x.shape[1:]).contiguous()
generator=torch.Generator().manual_seed(223)
actions=(torch.randn(16,5,generator=generator)*.38).clamp(-1,1).cuda()
outputs=[]
with torch.inference_mode():
 for f in sorted((V/'qat-snapshots').glob('b-*.pt')):
  tick=int(f.stem[2:]);s=fields(torch.load(f,map_location='cpu',weights_only=False))
  hidden=tile(s['hidden']);node=tile(s['graph_nodes'][:,0]);pos=tile(fields(s['physical'])['object_position_m'])
  goal=tile(s['goal_position_m']);x=torch.cat((hidden,node,actions),-1);results={}
  for profile in ['FP32','FP16','W8A8']:
   with exe.profile(profile),precision_phase(model,'imagination'):
    h=model.imagination(x,hidden);ctx=torch.cat((h,node),-1)
    results[profile]=dict(h=h,contact=model.contact_head(ctx),reward=model.reward_head(torch.cat([ctx,(pos-goal)/model.cfg.position_scale_m],-1)),
       residual=model.residual_head(torch.cat([ctx,actions],-1)))
  out=dict(t=tick*.1,geometry_valid=bool(s['geometry_valid'].all()),base_reward=results['FP32']['reward'].flatten().tolist())
  for name in ['FP16','W8A8']:
   z={}
   for field,pred in results[name].items():
    diff=pred-results['FP32'][field]
    z[field+'_mae']=float(diff.abs().mean());z[field+'_rmse']=float(diff.square().mean().sqrt())
    if field=='h':z['map']=diff.abs().reshape(16,16,8).mean(2).tolist()
   z['best']=int(results[name]['reward'].argmax())
   out[name]=z
  out['fp32_best']=int(results['FP32']['reward'].argmax());outputs.append(out)
assert len(outputs)>=50 and exe.calls['W8A8'] and exe.calls['FP16'] and all(np.isfinite(row['W8A8']['map']).all() for row in outputs)
(D/'probe.json').write_text(json.dumps(outputs))
(D/'provenance.json').write_text(json.dumps(dict(checkpoint=receipt['checkpoint_sha256'],updates=receipt['actual_updates'],calls=exe.calls,
    actions=actions.cpu().tolist(),scope='Paired neural subgraph from QAT weights; corrected-take QAT-master visual posterior snapshots. Fixed geometry/node context, identical action bank. Actual FP16 linear and CUDA INT8 GEMM. Error vs FP32 QAT master, independent of online selection.',
    modules=['imagination','contact_head','residual_head','reward_head']),indent=2))
print(len(outputs),exe.calls)
