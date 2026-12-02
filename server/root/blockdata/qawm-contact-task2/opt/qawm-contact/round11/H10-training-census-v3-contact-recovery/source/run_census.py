"""Complete image-free H10 census on frozen TRAIN windows and weights.

Batch throughput is diagnostic. It is not single-robot planning latency, an
optimizer update, a completed training phase, or a Task2 success result.
"""
from pathlib import Path
import os,sys,json,time,hashlib,traceback
import torch

ROOT=Path(__file__).resolve().parent.parent;I=ROOT/'inputs';OUT=ROOT/'census';OUT.mkdir(exist_ok=False)
S=ROOT.parent.parent
metadata=json.loads((I/'BINDINGS.json').read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
status=dict(phase='setup',pid=os.getpid(),actual_optimizer_updates=0,formal_result=False,training_only=True)
started=time.time()
def save(**v):
 status.update(v,epoch=time.time(),elapsed_s=time.time()-started)
 p=OUT/'status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(status,indent=2));t.replace(p)
save()
try:
 torch.set_num_threads(2);torch.manual_seed(0)
 device='cuda:0'
 source=I/'source';runtime=I/'runtime';framework=S/'source-v4-kernel5'
 helpers=ROOT.parent/'geometry-deployment-v1/package'
 sys.path[:0]=[str(source),str(runtime),str(framework),str(helpers)]
 for path,expected in [(source/'source-manifest.json',metadata['source_manifest_sha256']),
                       (runtime/'source-manifest.json',metadata['runtime_manifest_sha256']),
                       (I/'checkpoint.pt',metadata['checkpoint_sha256'])]:
  if sha(path)!=expected:raise ValueError('Frozen census input differs:'+str(path))
 from full_model import restore_full_model
 from joint_data import PublicJointEpisodes
 from joint_objective import batch_windows,observation_at
 from world_prior_observer import _subset
 from exact_repair_exit import install as install_repair
 from exact_geometry_execution import install as install_geometry
 payload=torch.load(I/'checkpoint.pt',map_location='cpu',weights_only=True)
 model=restore_full_model(payload,runtime_path=str(runtime),runtime_sha256=metadata['runtime_manifest_sha256'],device=device,backend='cudagraph').eval()
 model.training_abort_on_invalid_chain=False
 from coupled_friction_completion_candidate import install as install_recovery
 from normal_projection_history_candidate import install as install_history
 recovery=install_recovery(model);history_propagation=install_history(model)
 math_backend=dict(backend='reference_tensor_CUDAgraph_no_algebra_fusion',repair_identity_exit=install_repair(model.physics))
 geometry_backend=install_geometry(model,capture=True,event=lambda v:save(last_geometry_signature_check=v))
 bindings={}
 original=Path(metadata['source_root'])
 for name,binding in metadata['bindings'].items():
  path=I/Path(binding['path']).relative_to(original)
  if not path.resolve().is_relative_to(I.resolve()):raise ValueError('Input path escaped bundle')
  bindings[name]=dict(path=str(path),sha256=binding['sha256'])
 b=bindings;data=PublicJointEpisodes(b['dataset']['path'],b['dataset']['sha256'],b['labels']['path'],b['labels']['sha256'],
  b['quality']['path'],b['quality']['sha256'],events=b['events']['path'],event_sha=b['events']['sha256'])
 if any(e['entry']['split']!='train' for e in data.episodes):raise ValueError('TRAIN-only diagnostic')
 samples=data.windows('train',3,10);chosen=[(data.episodes[e],s) for e,s in samples]
 rows=[]
 for e,start in chosen:
  frame=start+3;fit=e['fit'];events=e['events']
  future=fit['fit_valid'][frame+1:frame+11].bool()&fit['com_projection_visible'][frame+1:frame+11].bool().any(-1)
  weak=(events['attachment_target'][frame:frame+10]>=.5)&(events['attachment_mask'][frame:frame+10]>0)
  rows.append(dict(episode_id=e['entry']['episode_id'],start=start,QA_complete=bool(e['qa'][frame:frame+10].all()),
    future_RGB_target_offsets=int(future.sum()),weak_any_finger_comotion_supported=bool(weak.any()),
    neural_ready=False,full_H10_valid=None,step_validity=None,trainable_at_frozen_weights=False))
 window=batch_windows(chosen,3,10);belief=None
 save(phase='past_RGB_history_only',parent_phase_updates=payload['resume']['phase_updates'],window_count=len(rows),
  architecture_parameters=sum(p.numel() for p in model.parameters()),H=10,burn_in=3,
  checkpoint_sha256=metadata['checkpoint_sha256'],future_RGB_passed_to_model=False)
 with torch.no_grad():
  for frame in range(4):belief=model.observe(observation_at(window,frame,device),belief)
  ready=belief.geometry_valid.all(-1)&belief.velocity_valid.reshape(-1)
  index=ready.nonzero(as_tuple=False).flatten()
  for n,value in enumerate(ready.cpu().tolist()):rows[n]['neural_ready']=bool(value)
  if len(index):
   actions=window['raw']['actions'][3:13].transpose(0,1).index_select(0,index.cpu()).to(device)
   current=_subset(belief,index)
   torch.cuda.synchronize();t=time.monotonic();save(phase='complete_image_free_H10',eligible_batch=len(index))
   prediction=model.imagine(current,actions)
   torch.cuda.synchronize();wall=time.monotonic()-t
   flags=prediction.step_validity.detach().bool().cpu()
   for local,global_index in enumerate(index.cpu().tolist()):
    row=rows[global_index];row['step_validity']=flags[local].tolist();row['full_H10_valid']=bool(flags[local].all())
    row['trainable_at_frozen_weights']=row['full_H10_valid'] and row['QA_complete'] and row['future_RGB_target_offsets']>0
   torch.save(dict(step_validity=flags,source_row_indices=index.cpu(),
      predicted_object_position_m=prediction.object_position_m.detach().cpu(),
      predicted_object_quaternion_wxyz=prediction.object_quaternion_wxyz.detach().cpu()),OUT/'predicted_training_rollouts.pt')
  else:wall=0.
 if int(model.world_optimizer_steps)!=int(payload['state_dict']['world_optimizer_steps']):raise RuntimeError('Census changed model counter')
 (OUT/'WINDOW_CENSUS.json').write_text(json.dumps(rows,indent=2)+'\n')
 first={}
 for row in rows:
  if row['step_validity'] and not row['full_H10_valid']:
   step=1+next(i for i,v in enumerate(row['step_validity']) if not v);first[str(step)]=first.get(str(step),0)+1
 save(phase='complete',window_count=len(rows),neural_ready_windows=sum(x['neural_ready'] for x in rows),
  complete_H10_valid_windows=sum(x['full_H10_valid'] is True for x in rows),
  trainable_H10_windows=sum(x['trainable_at_frozen_weights'] for x in rows),
  trainable_with_weak_comotion=sum(x['trainable_at_frozen_weights'] and x['weak_any_finger_comotion_supported'] for x in rows),
  first_failed_control_counts=first,batched_H10_wall_s=wall,
  scope='Frozen intermediate TRAIN checkpoint. Complete48-window accounting; not final accuracy, single-robot latency, H10 training updates or Task2 SR.',
  math_backend=math_backend,geometry_backend=geometry_backend,development_contact_recovery=recovery,baseline_arithmetic_history=history_propagation,
  optimizer_updates=0,hardware=dict(GPU=torch.cuda.get_device_name(0),torch=torch.__version__,CUDA=torch.version.cuda))
except BaseException as error:
 save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
