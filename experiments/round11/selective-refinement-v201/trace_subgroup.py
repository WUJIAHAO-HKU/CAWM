"""Find the first subgroup divergence on an existing development input.

This runs no optimizer, simulator, policy action or final-test observation.
Captured tensors are diagnostics, not latency measurements.
"""
from dataclasses import fields,make_dataclass,is_dataclass
from pathlib import Path
from types import MethodType
import argparse,json,sys,torch

D=Path(__file__).resolve().parent;F=D.parent/'rigid-position600-v182'

class TraceDone(Exception):pass

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--mode',choices=['full','subset'],required=True);a,_=p.parse_known_args()
 out=Path(a.output);out.mkdir(exist_ok=True);assert not (out/'TRACE.pt').exists()
 torch.set_num_threads(1);torch.manual_seed(0)
 cfg=json.loads((F/'PROTOCOL.json').read_text());sys.path.insert(0,str(D));sys.path.insert(0,cfg['model_source']['path'])
 from full_model import restore_full_model
 from cad_needle_physics import NeedlePhysicalState
 from instance_position_early_exit_v186 import install_for_comparison
 from predictor_substep_candidate import install as resolution
 from inference_static_residual_cache_candidate import install as static_residual
 from selective_refinement import take,expand_live
 m=restore_full_model(torch.load(F/'exports/M0/USER_FROZEN_V199/checkpoint.pt',map_location='cpu',weights_only=True),runtime_path=cfg['runtime']['path'],runtime_sha256=cfg['runtime']['sha256'],device='cuda:0',backend='tensor').eval()
 case=torch.load(D/'retry_cases.pt',map_location='cpu',weights_only=True)[1]
 base={f.name for f in fields(NeedlePhysicalState)};physical={k:v.to('cuda:0') for k,v in case['physical'].items()}
 State=make_dataclass('PublicCapturedState',[(k,torch.Tensor,None) for k in physical if k not in base],bases=(NeedlePhysicalState,))
 state=State(**physical);action=case['actions'].to('cuda:0');batch=len(action);indices=torch.tensor([2,5,10],device=action.device)
 events=[];counts={};audit_names=['last_position_audit','last_pressure_audit','last_load_aware_residual_audit']
 def packed(v):
  if torch.is_tensor(v):return v.detach().cpu().clone()
  if is_dataclass(v):return {f.name:packed(getattr(v,f.name)) for f in fields(v)}
  if isinstance(v,dict):return {k:packed(x) for k,x in v.items()}
  if isinstance(v,(list,tuple)):return [packed(x) for x in v]
  return v
 with torch.no_grad():
  static_residual(m);install_for_comparison(m.physics);resolution(m.physics,.0005)
  hidden=case['hidden'].to(action.device).expand(batch,-1);nodes=case['nodes'].to(action.device).expand(batch,-1,-1)
  h=m.imagination(torch.cat((hidden,nodes[:,0],action),-1),hidden);context=torch.cat((h,nodes[:,0]),-1)
  def callback(live,dt):
   dense=expand_live(live,indices,batch) if a.mode=='subset' else live
   result=m.predict_control_residual(context,action,dense,dt)
   result=result.index_select(0,indices) if a.mode=='subset' else result
   events.append(dict(kind='callback',ordinal=counts.get('callback',0),live=packed(live),result=packed(result)))
   counts['callback']=counts.get('callback',0)+1
   return result
  for name in ['_actuator_step','_project_positions','_velocity_solve']:
   old=getattr(m.physics,name)
   def wrap(*args,_old=old,_name=name,**kw):
    result=_old(*args,**kw);ordinal=counts.get(_name,0);counts[_name]=ordinal+1
    events.append(dict(kind=_name,ordinal=ordinal,result=packed(result),audits={n:packed(getattr(m.physics,n,None)) for n in audit_names}))
    if _name=='_velocity_solve' and ordinal==11:raise TraceDone()
    return result
   setattr(m.physics,name,wrap)
  if a.mode=='subset':state=take(state,indices,batch);control=action.index_select(0,indices)
  else:control=action
  try:m.physics.step(state,control,callback)
  except TraceDone:pass
 torch.save(dict(mode=a.mode,case=case['id'],indices=indices.cpu(),batch=batch,counts=counts,events=events),out/'TRACE.pt')
 print(json.dumps(dict(mode=a.mode,case=case['id'],counts=counts,optimizer_updates=0)))

if __name__=='__main__':main()
