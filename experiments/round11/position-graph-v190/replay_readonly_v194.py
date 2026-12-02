"""Bounded fixed-training-window replay; no optimizer and no test inputs."""
from pathlib import Path
import argparse,json,sys,time,signal,hashlib,traceback,types,contextlib
import torch

def write(p,v):
 p=Path(p);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(v,indent=2,allow_nan=False));q.replace(p)

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--output',required=True);p.add_argument('--device',default='cpu')
 p.add_argument('--microtrace',action='store_true')
 p.add_argument('--startup-check-only',action='store_true')
 p.add_argument('--near-step',type=float)
 p.add_argument('--rotational-position',action='store_true')
 p.add_argument('--position-iterations',type=int)
 p.add_argument('--backward',action='store_true')
 p.add_argument('--rollout-horizon',dest='horizon',type=int,default=1)
 p.add_argument('--all-support-fallback',action='store_true')
 a,_=p.parse_known_args();out=Path(a.output);out.mkdir(exist_ok=True,parents=True)
 torch.set_num_threads(1);torch.manual_seed(0)
 signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Replay 1200s bound')));signal.alarm(1200)
 B=Path('/opt/qawm-contact');D=B/'round11/continuation600-v175'
 cfg=json.loads((D/'PROTOCOL.json').read_text())
 from full_model import FullVisualQAWMContact,project_points
 from joint_data import PublicJointEpisodes
 from joint_objective import batch_windows,full_joint_objective,frame_context,observation_at
 # Read-only loss evaluation retains all arithmetic, omitting the training-only
 # assertion that a tensor must require gradients inside torch.no_grad().
 import inspect
 from readonly_objective_v194 import prepare as readonly_objective
 full_joint_objective,objective_proof=readonly_objective(full_joint_objective)
 write(out/'OBJECTIVE_BINDING.json',objective_proof)
 from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig
 from integrated_entry import prepare_integrated_model
 manifests=cfg['data']['manifests'];args={}
 for k in ['dataset','labels','quality']:
  args[{'dataset':'data','labels':'labels','quality':'quality'}[k]]=manifests[k]['path']
  args[{'dataset':'data_sha','labels':'label_sha','quality':'quality_sha'}[k]]=manifests[k]['sha256']
 args.update(events=manifests['events']['path'],event_sha=manifests['events']['sha256'])
 write(out/'status.json',dict(phase='loading_data',pid=__import__('os').getpid(),epoch=time.time()))
 data=PublicJointEpisodes(**args);index={e['entry']['episode_id']:e for e in data.episodes}
 checkpoints=[('frozen300',Path(cfg['parents']['M0']['checkpoint']['path'])),('H1_200',D/'runs/M0/H1/checkpoint.pt'),('H5_110',D/'runs/M0/H5/checkpoint.pt')]
 payload=torch.load(checkpoints[0][1],map_location='cpu',weights_only=True)
 model=FullVisualQAWMContact(NativeCubeModelConfig(**payload['config'])).to(a.device)
 prepare_integrated_model(model,backend='tensor',compile_geometry=False,strict=False)
 if a.near_step is not None:
  from predictor_substep_candidate import install as set_resolution
  write(out/'RESOLUTION.json',set_resolution(model.physics,a.near_step))
 if a.rotational_position:
  if a.all_support_fallback:from full_support_position import install
  else:from rotational_position import install
  write(out/'POSITION_CANDIDATE.json',install(model))
 if a.position_iterations:
  from dataclasses import replace
  model.physics.position_specification=replace(model.physics.position_specification,iterations=a.position_iterations)
 model.train()
 if a.startup_check_only:
  write(out/'STARTUP_CHECK.json',dict(passed=True,objective=objective_proof,position_type=type(model.physics).__name__,optimizer_updates=0))
  return
 micro=[]
 if a.microtrace:
  checkpoints=checkpoints[1:2]
  for method in ['_project_positions','_velocity_solve']:
   original_method=getattr(model.physics,method)
   def hook(s,*args,_fn=original_method,_name=method,**kwargs):
    result=_fn(s,*args,**kwargs)
    delta=(result.object_position_m-s.object_position_m).norm(dim=-1)
    speed=result.object_velocity_m_s.norm(dim=-1)
    rec=dict(method=_name,call=len(micro),delta_um=(delta*1e6).tolist(),speed_m_s=speed.tolist())
    if _name=='_project_positions':
     gaps=model.physics._gaps_complete(result)[0]
     rec['violation_um']=((-gaps).clamp_min(0).amax(-1)*1e6).tolist()
     if bool((gaps < -1e-10).any()):rec['gaps_um']=(gaps*1e6).tolist()
    if bool((delta>10e-6).any() or (speed>.002).any()):
     rec.update(before={k:getattr(s,k).tolist() for k in ['object_position_m','object_velocity_m_s','object_angular_velocity_rad_s','object_quaternion_wxyz']},after={k:getattr(result,k).tolist() for k in ['object_position_m','object_velocity_m_s','object_angular_velocity_rad_s','object_quaternion_wxyz']})
    micro.append(rec)
    return result
   setattr(model.physics,method,hook)
   try:(out/(method+'-source.txt')).write_text(inspect.getsource(original_method))
   except (OSError,TypeError):(out/(method+'-source.txt')).write_text(repr(original_method))
 windows=[('spike196',[('202611040020',23),('202611040010',51),('202611040012',20),('202611040001',32)]),
          ('spike189',[('202611030002',15),('202611040020',33),('202611040006',19),('202611040001',11)]),
          ('spike190',[('202611040012',52),('202611030002',29),('202611040003',30),('202611040016',7)])]
 if a.microtrace:windows=windows[1:2]
 records=[];original=model.imagine
 def state(s):
  return {k:getattr(s,k).detach().cpu().tolist() for k in ['object_position_m','object_velocity_m_s','object_quaternion_wxyz','object_angular_velocity_rad_s','finger_tip_m','finger_velocity_m_s','contact_probability']}
 capture={}
 def imagine(belief,actions,*args,**kwargs):
  capture['input']=state(belief.physical);capture['actions']=actions.detach().cpu().tolist()
  pred=original(belief,actions,*args,**kwargs)
  capture['output']=[state(s) for s in pred.states]
  capture['validity']=pred.step_validity.detach().cpu().tolist()
  capture['prediction']=pred
  return pred
 model.imagine=imagine
 try:
  for label,path in checkpoints:
   payload=torch.load(path,map_location='cpu',weights_only=True);model.load_state_dict(payload['state_dict'],strict=True)
   binding=dict(label=label,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),counts=payload['resume']['phase_updates'])
   for name,items in windows:
    write(out/'status.json',dict(phase='replay',checkpoint=label,window=name,epoch=time.time(),pid=__import__('os').getpid()))
    capture.clear();start=time.monotonic();ep=batch_windows([(index[e],i) for e,i in items],3,a.horizon)
    with (contextlib.nullcontext() if a.backward else torch.no_grad()):
     loss,motion,stats=full_joint_objective(model,ep,0,3,a.horizon,a.device)
     record=dict(checkpoint=binding,window=name,items=items,elapsed_s=time.monotonic()-start,loss=None if loss is None else float(loss),stats=stats)
     pred=capture.pop('prediction',None)
     if pred is not None:
      future=observation_at(ep,4,a.device);px,depth=project_points(pred.object_position_m[:,0,None],future.intrinsic,future.camera_to_world)
      capture.update(future_predicted_pixels=px[:,:,0].detach().cpu().tolist(),future_camera_depth_m=depth[:,:,0].detach().cpu().tolist(),future_target_pixels=ep['fit']['com_projection_px'][4].tolist())
     record['trace']=capture.copy()
    if a.backward and loss is not None:
     model.zero_grad(set_to_none=True);loss.backward()
     gradients={n:dict(finite=bool(torch.isfinite(p.grad).all()),maximum=float(p.grad.detach().abs().max())) for n,p in model.named_parameters() if p.grad is not None}
     record['gradients']=dict(all_finite=all(v['finite'] for v in gradients.values()),nonzero_tensors=sum(v['maximum']>0 for v in gradients.values()),tensors=gradients)
    def serialize(v):
     if torch.is_tensor(v):return v.detach().cpu().tolist()
     if isinstance(v,dict):return {k:serialize(x) for k,x in v.items()}
     if isinstance(v,(str,bool,int,float,type(None))):return v
     return str(v)
    record['physical_audits']={k:serialize(getattr(model.physics,k,None)) for k in ['last_integrated_physics_audit','last_position_audit','last_load_aware_residual_audit','last_contact_audit','last_physics_feasible']}
    records.append(record);write(out/'replay.json',records)
    if a.microtrace:write(out/'microtrace.json',micro)
    print(json.dumps(dict(checkpoint=label,window=name,loss=record['loss'],motion=stats.get('terms',{}).get('motion_COM'),elapsed_s=record['elapsed_s'],rejected=stats.get('rejected'))),flush=True)
  write(out/'status.json',dict(phase='complete',records=len(records),optimizer_updates=0,device=a.device,epoch=time.time()))
 except BaseException as e:
  write(out/'status.json',dict(phase='failed',error=repr(e),traceback=traceback.format_exc(),epoch=time.time()));raise

if __name__=='__main__':main()
