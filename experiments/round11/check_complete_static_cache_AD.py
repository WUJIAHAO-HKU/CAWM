"""Actual TRAIN B4 full-H1 transition and neural VJP comparison on CPU.

This numerical replay never updates weights and never counts as a task result.
Failed physical rows remain failed; it compares the original outputs/flags too.
"""
from pathlib import Path
import os,sys,json,time,hashlib,shutil,gc,signal,traceback
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
import torch
torch.set_num_threads(2)
B=Path('/opt/qawm-contact');base=B/'round11';r=base/'matched-contact-campaign-v5-visual-reference'
runtime=base/'integrated-release-v7-margin2';out=base/'complete-static-cache-AD-check-v1';out.mkdir(exist_ok=False)
(out/'source').mkdir();shutil.copyfile(base/'exact_geometry_execution.py',out/'source/exact_geometry_execution.py')
sys.path[:0]=[str(out/'source'),str(r/'source'),str(runtime),str(B/'source-v4-kernel5'),str(base/'canonical-runtime-v9-prioritized-curation')]
from full_model import restore_full_model
from joint_data import PublicJointEpisodes
from joint_objective import batch_windows,frame_context,DEFAULT_WEIGHTS
from exact_repair_exit import install as install_repair
from exact_geometry_execution import install as install_constants

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
status=dict(phase='setup',pid=os.getpid(),actual_optimizer_updates=0,GPU_used=False,formal_result=False)
started=time.time()
def save(**x):
 status.update(x,elapsed_s=time.time()-started,epoch=time.time());p=out/'status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(status,indent=2));t.replace(p)
def terminate(signum,frame):raise SystemExit('Bounded numerical replay interrupted; no formal model changed')
signal.signal(signal.SIGTERM,terminate)
save()
try:
 shutil.copyfile(r/'runs/M0/seed0/H1/checkpoint.pt',out/'checkpoint.pt')
 payload=torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=True);count=payload['resume']['phase_updates']['H1']
 logs=[json.loads(x) for x in (r/'runs/M0/seed0/H1/training.jsonl').read_text().splitlines()]
 commit=next(x for x in reversed(logs) if x.get('optimizer_committed') and x['phase_updates_after']==count)
 ready=json.loads((r/'READY.json').read_text())['bindings']
 data=PublicJointEpisodes(ready['dataset']['path'],ready['dataset']['sha256'],ready['labels']['path'],ready['labels']['sha256'],
  ready['quality']['path'],ready['quality']['sha256'],events=ready['events']['path'],event_sha=ready['events']['sha256'])
 episodes={str(e['entry']['episode_id']):e for e in data.episodes}
 selected=[(episodes[eid],start) for eid,start in zip(commit['episode_id'],commit['frame_or_start'])]
 save(parent_phase_updates=payload['resume']['phase_updates'],checkpoint_sha256=sha(out/'checkpoint.pt'),
  adapter_sha256=sha(out/'source/exact_geometry_execution.py'),selected=[dict(episode_id=e['entry']['episode_id'],start=s) for e,s in selected],
  batch=4,H=1,scope='Frozen current TRAIN neural checkpoint, identical original full transition/physics and visual losses; no optimization or control')
 runs=[]
 for name,use_cache in [('reference',False),('cached',True)]:
  model=restore_full_model(payload,runtime_path=str(runtime),runtime_sha256=payload['training_protocol']['runtime_manifest_sha256']).train()
  model.training_abort_on_invalid_chain=False;install_repair(model.physics,enable_training=True)
  cache=install_constants(model,capture=False) if use_cache else None
  window=batch_windows(selected,3,1);save(phase=name+'_full_forward')
  belief,visual,support,o=frame_context(model,window,3,3,'cpu')
  if not bool(belief.geometry_valid.all() and belief.velocity_valid.all()):raise RuntimeError('Frozen B4 neural state not ready')
  actions=window['raw']['actions'][3:4].transpose(0,1)
  prediction=model.imagine(belief,actions)
  names=['object_position_m','object_velocity_m_s','object_quaternion_wxyz','object_angular_velocity_rad_s',
    'contact_probability','event_logits','reward','uncertainty','residual_impulse','predicted_visibility_logits','feasible','step_validity']
  outputs={key:getattr(prediction,key).detach().clone() for key in names}
  scales=dict(object_position_m=model.cfg.position_scale_m,object_velocity_m_s=model.cfg.velocity_scale_m_s,
   object_angular_velocity_rad_s=model.cfg.velocity_scale_m_s/(2*model.cfg.cube_half_side_m),
   uncertainty=model.cfg.position_scale_m,residual_impulse=model.cfg.mass_kg*model.cfg.velocity_scale_m_s)
  loss=sum(DEFAULT_WEIGHTS[k]*v for k,v in visual.items())
  for key in names:
   value=getattr(prediction,key)
   if not value.is_floating_point():continue
   weight=torch.linspace(.25,1.,value.numel(),dtype=value.dtype).reshape_as(value)
   loss=loss+(value*weight).mean()/scales.get(key,1.)
  if not bool(torch.isfinite(loss)):raise RuntimeError('Nonfinite replay probe objective')
  save(phase=name+'_full_backward',physical_step_validity=prediction.step_validity.tolist(),probe_loss=float(loss.detach()))
  loss.backward();gradients={}
  for key,param in model.named_parameters():
   if param.grad is not None and not bool(torch.isfinite(param.grad).all()):raise RuntimeError('Nonfinite gradient:'+key)
   gradients[key]=None if param.grad is None else param.grad.detach().clone()
  torch.save(dict(outputs=outputs,gradients=gradients),out/(name+'-outputs-and-VJP.pt'))
  runs.append(dict(name=name,cache=cache,world_counter_unchanged=int(model.world_optimizer_steps)==count))
  del model,belief,prediction,loss,visual,window,gradients,outputs;gc.collect()
 a=torch.load(out/'reference-outputs-and-VJP.pt',map_location='cpu',weights_only=True)
 b=torch.load(out/'cached-outputs-and-VJP.pt',map_location='cpu',weights_only=True)
 forward={k:torch.equal(a['outputs'][k],b['outputs'][k]) for k in a['outputs']}
 grad={}
 for key,left in a['gradients'].items():
  right=b['gradients'][key]
  identical=(left is None and right is None) or (left is not None and right is not None and torch.equal(left,right))
  accepted=identical or (left is not None and right is not None and torch.allclose(left,right,rtol=1e-5,atol=1e-6))
  grad[key]=dict(bitwise_equal=identical,accepted=accepted,max_absolute_error=None if left is None or right is None else float((left-right).abs().max()))
 if not all(forward.values()) or not all(x['accepted'] for x in grad.values()):raise RuntimeError('Complete numerical/VJP comparison rejected')
 save(phase='complete',forward_bitwise_equal=forward,neural_VJP=grad,runs=runs,
  all_neural_VJPs_accepted=True,actual_optimizer_updates=0,GPU_used=False,formal_result=False,
  physical_or_task_success_claimed=False,architecture_constraints_iterations_H_batch_unchanged=True)
except BaseException as error:
 save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
