"""Fixed500 TRAIN-only perception repair; world updates are not incremented."""
import argparse,hashlib,json,os,random,sys,time,traceback
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
status=dict(phase='preflight',pid=os.getpid(),actual_perception_repair_updates=0,actual_world_updates_this_job=0,qualified=False)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(**kw):
 status.update(kw,elapsed_s=time.monotonic()-start);f=a.output/'status.json.tmp';f.write_text(json.dumps(status,indent=2));f.replace(a.output/'status.json')
save()
try:
 b=json.loads(a.bundle.read_text())
 for key in ('source','runtime','native','checkpoint','dataset','labels','quality','recipe'):
  if sha(b[key]['path'])!=b[key]['sha256']:raise ValueError('Fixed binding differs:'+key)
 if 'QAWM_INHERITED_GPU_LEASE_FD' not in os.environ:raise RuntimeError('Exclusive inherited GPU lease required')
 import fcntl
 fcntl.flock(int(os.environ['QAWM_INHERITED_GPU_LEASE_FD']),fcntl.LOCK_EX|fcntl.LOCK_NB)
 import torch
 torch.set_num_threads(3);torch.cuda.set_per_process_memory_fraction(.8,0)
 sys.path[:0]=[str(Path(b[k]['path']).parent) for k in ('source','runtime','native')]
 from full_model import restore_full_model,ARCHITECTURE
 from joint_data import PublicJointEpisodes
 from joint_objective import batch_windows,grounding_objective,DEFAULT_WEIGHTS
 recipe=json.loads(Path(b['recipe']['path']).read_text())
 if recipe['updates']!=500 or recipe['effective_batch']!=16:raise ValueError('Fixed repair budget differs')
 data=PublicJointEpisodes(b['dataset']['path'],b['dataset']['sha256'],b['labels']['path'],b['labels']['sha256'],b['quality']['path'],b['quality']['sha256'])
 if {str(e['entry']['episode_id']) for e in data.episodes}!={str(i) for i in range(202610601,202610605)}:raise ValueError('Only original101 TRAIN frames permitted')
 samples=[(i,f) for i,e in enumerate(data.episodes) for f in range(len(e['raw']['observations']['rgb'])) if e['entry']['split']=='train']
 if len(samples)!=101:raise ValueError('All101 TRAIN frames retained; no readiness/reference screening')
 positive=torch.zeros(2,dtype=torch.long);negative=positive.clone();unknown=positive.clone()
 for episode in data.episodes:
  raw=episode['raw']['labels']['keypoints_visible'][:,:,0].bool()
  supported=episode['fit']['com_projection_visible'].bool()&episode['fit']['fit_valid'][:,None].bool()
  known=(~raw)|supported
  positive+=supported.sum(0);negative+=((~raw)&(~supported)).sum(0);unknown+=(~known).sum(0)
 supervision=dict(positive=positive.tolist(),weak_negative=negative.tolist(),unknown=unknown.tolist())
 if supervision!=dict(positive=[58,58],weak_negative=[2,15],unknown=[41,28]):raise ValueError('Frozen TRAIN supervision-count mismatch')
 (a.output/'TRAIN_VISIBILITY_TARGET_AUDIT.json').write_text(json.dumps(supervision,indent=2))
 parent=torch.load(b['checkpoint']['path'],map_location='cpu',weights_only=True)
 if parent['resume']['phase_updates']!=dict(grounding=1000,H1=33,H5=0,H10=0):raise ValueError('Fixed current33 parent required')
 model=restore_full_model(parent,runtime_path=Path(b['runtime']['path']).parent,runtime_sha256=b['runtime']['sha256'],device='cuda:0',backend='tensor',allow_observer_migration=True)
 for param in model.parameters():param.requires_grad_(True)
 initial_state={n:v.detach().cpu().clone() for n,v in model.state_dict().items()}
 visual_prefixes=('vision.','visibility_head.','orientation_head.','node_roi_project.','edge_roi_project.')
 named=list(model.named_parameters());vision=[v for n,v in named if n.startswith(visual_prefixes)];other=[v for n,v in named if not n.startswith(visual_prefixes)]
 optimizer=torch.optim.AdamW([dict(params=vision,lr=3e-4,qawm_role='vision'),dict(params=other,lr=1e-4,qawm_role='other')],weight_decay=1e-4)
 optimizer.load_state_dict(parent['resume']['optimizer'])
 for group in optimizer.param_groups:group['lr']=3e-4 if group['qawm_role']=='vision' else 1e-4;group['weight_decay']=1e-4
 torch.set_rng_state(parent['resume']['torch_rng'])
 if parent['resume']['cuda_rng'] is not None:torch.cuda.set_rng_state_all(parent['resume']['cuda_rng'])
 sampler=random.Random(recipe['sampler_seed']);order=[];cursor=0;draw_counts=[0]*len(samples);evidence={}
 protocol=dict(schema='fixed-train-only-perception-repair-v1',architecture=ARCHITECTURE,
  source_manifest_sha256=b['source']['sha256'],runtime_manifest_sha256=b['runtime']['sha256'],framework_sha256=b['native']['sha256'],
  dataset_sha256=b['dataset']['sha256'],labels_sha256=b['labels']['sha256'],quality_sha256=b['quality']['sha256'],
  parent_checkpoint_sha256=b['checkpoint']['sha256'],parent_phase_counts=parent['resume']['phase_updates'],
  recipe_sha256=b['recipe']['sha256'],recipe=recipe,NN_parameters=sum(p.numel() for p in model.parameters()),
  optimizer_restored=True,Adam_moments_preserved=True,phase_LR_applied_after_optimizer_restore=True,
  all_parameters_require_grad=True,no_model_or_fit_valid_screening=True,all101_TRAIN_frames=True,
  new_phase_sampler='predeclared seed0 permutation without replacement; parent sampler/RNG retained in lineage',
  no_development_or_new_blind_images_in_training=True,qualified=False)
 (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2))
 def checkpoint(count):
  out=dict(config=parent['config'],architecture=ARCHITECTURE,architecture_config=model.architecture_config,
   state_dict={n:v.detach().cpu() for n,v in model.state_dict().items()},
   training_protocol=dict(parent['training_protocol'],architecture=ARCHITECTURE,formal=False,phase='perception_repair',effective_batch=16,physical_microbatch=16,target_phase_updates=500,vision_learning_rate=3e-4,learning_rate=1e-4,
    observer_repair_protocol=protocol,full_source_sha256=hashlib.sha256(json.dumps({q.name:sha(q) for q in Path(__file__).parent.glob('*.py')},sort_keys=True).encode()).hexdigest(),full_source_files={q.name:sha(q) for q in Path(__file__).parent.glob('*.py')},full_source_manifest_sha256=b['source']['sha256'],parent_training_recipe_sha256=parent['training_protocol'].get('training_recipe_sha256'),training_recipe_sha256=b['recipe']['sha256'],runtime_manifest_sha256=b['runtime']['sha256']),
   physical_provenance=model.integrated_physics_provenance,
   resume=dict(parent['resume'],phase_key='perception_repair',phase_updates=dict(parent['resume']['phase_updates'],perception_repair=count),
    optimizer=optimizer.state_dict(),sampler_rng=sampler.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
    order=order,cursor=cursor,pending=0,pending_rows=[],pending_gradients={}),
   lineage=dict(parent_checkpoint_sha256=b['checkpoint']['sha256'],parent_optimizer_steps=int(parent['state_dict']['optimizer_steps']),
    optimizer_updates_this_branch=count,world_updates_this_branch=0,stage='perception_repair',formal_complete=False))
  temp=a.output/'checkpoint.pt.tmp';torch.save(out,temp);temp.replace(a.output/'checkpoint.pt')
 checkpoint(0)
 torch.cuda.synchronize();train_start=time.monotonic()
 with (a.output/'training.jsonl').open('w') as log:
  for update in range(500):
   indices=[]
   while len(indices)<16:
    if cursor>=len(order):order=list(range(101));sampler.shuffle(order);cursor=0
    idx=order[cursor];cursor+=1;indices.append(idx);draw_counts[idx]+=1
   chosen=[(data.episodes[samples[i][0]],samples[i][1]) for i in indices]
   episode=batch_windows(chosen,0,0);model.train();optimizer.zero_grad(set_to_none=True)
   loss,stats=grounding_objective(model,episode,0,0,'cuda:0',DEFAULT_WEIGHTS)
   if not bool(torch.isfinite(loss)):raise RuntimeError('Nonfinite repair loss')
   loss.backward();groups={}
   for name,param in named:
    g=groups.setdefault(name.split('.')[0],dict(tensors=0,nonzero_gradients=0,maximum_gradient=0.))
    g['tensors']+=1
    if param.grad is not None:
     if not bool(torch.isfinite(param.grad).all()):raise RuntimeError('Nonfinite gradient:'+name)
     peak=float(param.grad.detach().abs().max());g['maximum_gradient']=max(g['maximum_gradient'],peak);g['nonzero_gradients']+=int(peak>0)
   torch.nn.utils.clip_grad_norm_(model.parameters(),10.);optimizer.step()
   model.optimizer_steps.add_(1);model.perception_optimizer_steps.add_(1)
   if int(model.world_optimizer_steps)!=33:raise RuntimeError('Auxiliary repair must never claim world updates')
   row=dict(update=update+1,sample_indices=indices,loss=float(loss.detach()),stats=stats,
    phase='perception_repair',world_updates_this_job=0,total_model_optimizer_steps=int(model.optimizer_steps),
    model_perception_steps=int(model.perception_optimizer_steps),inherited_world_steps=int(model.world_optimizer_steps),
    gradient_evidence=groups,elapsed_s=time.monotonic()-train_start)
   log.write(json.dumps(row)+'\n');log.flush()
   if (update+1)%50==0:checkpoint(update+1)
   save(phase='training',actual_perception_repair_updates=update+1,current_loss=float(loss.detach()),world_steps=33)
 checkpoint(500);changed={}
 for name,param in named:
  group=changed.setdefault(name.split('.')[0],dict(tensors=0,changed=0));group['tensors']+=1;group['changed']+=int(not torch.equal(initial_state[name],param.detach().cpu()))
 save(phase='complete',actual_perception_repair_updates=500,world_steps=33,checkpoint_sha256=sha(a.output/'checkpoint.pt'),
  total_model_optimizer_steps=int(model.optimizer_steps),model_perception_steps=int(model.perception_optimizer_steps),
  changed_parameters=changed,all101_draw_counts=draw_counts,peak_allocated_bytes=torch.cuda.max_memory_allocated())
except BaseException as error:save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
