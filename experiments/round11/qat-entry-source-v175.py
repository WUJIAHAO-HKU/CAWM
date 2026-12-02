"""Train-only calibration and resumable paired complete-task QAT.

No legacy/core teacher, fitted-pose posterior, fake physical score, or implicit
budget reduction is accepted. An unfinished component resumes its gradient
transaction; it never becomes an optimizer update merely because a job ended.
"""
from pathlib import Path
import argparse,dataclasses,hashlib,json,os,platform,random,sys,time,traceback

def main():
 p=argparse.ArgumentParser()
 for name in ('model-source','model-source-sha','framework-source','runtime','runtime-sha','teacher','teacher-sha',
              'dataset','dataset-sha','labels','labels-sha','quality','quality-sha','events','events-sha','campaign','score-source','score-sha','output'):
  p.add_argument('--'+name,required=True)
 p.add_argument('--teacher-training-source',required=True);p.add_argument('--teacher-training-source-sha',required=True)
 p.add_argument('--stage',choices=('calibrate','fit'),required=True);p.add_argument('--initialization');p.add_argument('--resume')
 p.add_argument('--reward-sidecar');p.add_argument('--reward-sha')
 p.add_argument('--seed',type=int,choices=(0,1,2),required=True);p.add_argument('--device',choices=('cpu','cuda'),default='cuda');p.add_argument('--gpu',type=int,default=0)
 p.add_argument('--max-seconds',type=float,default=7200);p.add_argument('--microbatch',type=int,default=4)
 p.add_argument('--recipes',default='ordinary,contact');p.add_argument('--calibration-windows-per-H',type=int,default=4)
 a=p.parse_args();out=Path(a.output).resolve()
 if not a.resume and any((out/name).exists() for name in ['status.json','protocol.json','calibration-resume.pt','paired-resume.pt','calibrated-initialization.pt']):raise ValueError('QAT output already has scientific state; explicit resume required')
 out.mkdir(parents=True,exist_ok=True);started=time.monotonic();lease=None
 status=dict(phase='setup',pid=os.getpid(),formal=False,registered_fixed10_study=True,qualification_promoted=False,actual_qat_optimizer_updates={},complete=False)
 from protocol import sha,verified_source,validate_formal_teacher,validate_train_ids,atomic_json,sample_identifiers,verify_imported_module
 def save_status():status['elapsed_s']=time.monotonic()-started;atomic_json(out/'status.json',status)
 save_status()
 try:
  if a.device=='cuda':
   import fcntl,subprocess
   lease=Path(f'/opt/qawm-contact/leases/gpu{a.gpu}.lock').open('a+');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
   uuid=subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
   apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'],text=True)
   if any(line.split(',')[0].strip()==uuid for line in apps.splitlines()):raise RuntimeError('Owned QAT GPU is occupied')
   os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu);status['GPU_preflight']=apps
  os.environ.setdefault('OMP_NUM_THREADS','3');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
  import torch
  torch.set_num_threads(1);torch.manual_seed(a.seed);random.seed(a.seed)
  if a.device=='cuda':torch.cuda.manual_seed_all(a.seed);torch.cuda.set_per_process_memory_fraction(.8,0)
  device='cuda:0' if a.device=='cuda' else 'cpu'
  hardware=dict(python=sys.version,platform=platform.platform(),torch=str(torch.__version__),torch_cuda=torch.version.cuda,
      cudnn=torch.backends.cudnn.version(),device=device,GPU=None)
  if a.device=='cuda':hardware['GPU']=dict(name=torch.cuda.get_device_name(0),total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,training_memory_fraction=.8)
  source=verified_source(a.model_source,a.model_source_sha);verified_source(a.runtime,a.runtime_sha)
  sys.path[:0]=[str(Path(a.model_source).resolve()),str(Path(a.runtime).resolve()),str(Path(a.framework_source).resolve())]
  from full_model import FullVisualQAWMContact,ARCHITECTURE,restore_full_model,InvalidPhysicalTrainingChain
  from joint_data import PublicJointEpisodes
  from joint_objective import batch_windows,DEFAULT_WEIGHTS
  from profiles import prepare_switchable,set_precision_profile,calibration_mode,scale_report,master_digest,tensor_digest,PROFILES
  from objectives import RankingPolicy,candidate_actions,select_rows,bind_formal_score
  from training import RECIPES,CommonBatchRejected,ScaledGradientOverflow,teacher_bundle,component_plan,backward_task,backward_ranking,finite_gradient_evidence
  imported_sources={name:verify_imported_module(name,Path(a.model_source)/(name+'.py')) for name in ('full_model','joint_data','joint_losses','joint_objective')}
  for tail in ('contracts','model','physics','data'):
   name='Mini.contact_physics_v1.native_model.'+tail;imported_sources[name]=verify_imported_module(name,Path(a.framework_source)/'Mini/contact_physics_v1/native_model'/(tail+'.py'))
  campaign=Path(a.campaign).resolve();contract=json.loads((campaign/'training_protocol.json').read_text())
  bind_formal_score(a.score_source,a.score_sha)
  campaign_hashes={name:sha(campaign/name) for name in ('architecture_contract.json','training_protocol.json','quantization_matrix.json')}
  if a.max_seconds>contract['float_joint']['per_job_wall_bound_s']:raise ValueError('QAT block exceeds the registered owned-job bound')
  if sha(a.teacher)!=a.teacher_sha:raise ValueError('Formal float-teacher SHA mismatch')
  payload=torch.load(a.teacher,map_location='cpu',weights_only=True)
  bindings=dict(runtime_manifest_sha256=a.runtime_sha,dataset_manifest_sha256=a.dataset_sha,
      weak_image_label_manifest_sha256=a.labels_sha,quality_sha256=a.quality_sha,event_manifest_sha256=a.events_sha,
      reward_sidecar_manifest_sha256=a.reward_sha)
  teacher_counts=validate_formal_teacher(payload,contract,architecture=ARCHITECTURE,bindings=bindings,seed=a.seed)
  if contract.get('matched_fixed10_teacher_binding'):
   if payload['training_protocol']['campaign_manifest_hashes']!=contract['matched_fixed10_teacher_binding']['parent_campaign_manifest_hashes']:raise ValueError('Actual fixed10 parent campaign binding changed')
  else:
   for name,digest in campaign_hashes.items():
    if payload['training_protocol']['campaign_manifest_hashes'].get(name)!=digest:raise ValueError('Teacher/QAT formal contract differs:'+name)
  from teacher_entry_binding import verify_teacher_entry
  teacher_entry=verify_teacher_entry(payload,a.teacher_training_source,a.teacher_training_source_sha)
  teacher=restore_full_model(payload,runtime_path=a.runtime,runtime_sha256=a.runtime_sha,device=device,backend='tensor').eval()
  from matched_contact_observer_install import install as matched_observer
  matched_observer(teacher)
  for param in teacher.parameters():param.requires_grad_(False)
  teacher_digest=tensor_digest(teacher.state_dict())
  data=PublicJointEpisodes(a.dataset,a.dataset_sha,a.labels,a.labels_sha,a.quality,a.quality_sha,events=a.events,event_sha=a.events_sha,
      reward_sidecar=a.reward_sidecar,reward_sha=a.reward_sha)
  validate_train_ids(data,contract);atomic_json(out/'data-readiness.json',data.readiness())
  if contract.get('reward_contract'):
   reward_contract_path=campaign/contract['reward_contract'];reward_contract=json.loads(reward_contract_path.read_text())
   if reward_contract.get('required_for_formal_joint',False):
    if data.reward_manifest is None:raise ValueError('Trusted environment scalar reward-only sidecar is required')
    if data.reward_manifest.get('reward_contract_sha256')!=sha(reward_contract_path) or data.reward_manifest.get('environment_feedback_source_sha256')!=reward_contract['source_sha256']:
     raise ValueError('Reward feedback differs from the main teacher frozen contract')
  recipes=a.recipes.split(',')
  if len(set(recipes))!=len(recipes) or any(r not in RECIPES for r in recipes):raise ValueError('Unknown/duplicate QAT recipe')
  batch=contract['float_joint']['effective_batch'];target=contract['QAT']['ordinary_and_contact_updates'];profiles=tuple(contract['QAT']['profiles'])
  if profiles!=PROFILES or target!=300:raise ValueError('This release binds bothFP16/W8A8 and300 matched optimizer updates')
  if a.microbatch<1 or a.microbatch>batch or batch%a.microbatch:raise ValueError('Explicit microbatch must divide unchanged effective batch')
  if a.calibration_windows_per_H<1:raise ValueError('Positive train-only calibration count required')
  windows={h:data.windows('train',3,h) for h in (1,5,10)}
  if any(not rows for rows in windows.values()):raise ValueError('Formal H1/H5/H10 windows must exist without padding')
  policy=RankingPolicy();qat_source=Path(__file__).resolve().parent
  qat_files={f.name:sha(f) for f in qat_source.glob('*.py')};source_digest=hashlib.sha256(json.dumps(qat_files,sort_keys=True).encode()).hexdigest()
  protocol=dict(schema='qawm-formal-full-task-paired-QAT-v1',stage=a.stage,teacher_checkpoint_sha256=a.teacher_sha,
      architecture=ARCHITECTURE,model_source_manifest_sha256=a.model_source_sha,runtime_manifest_sha256=a.runtime_sha,
      teacher_training_entry=teacher_entry,teacher_training_source_sha256=a.teacher_training_source_sha,
      hardware_software=hardware,
      imported_sources=imported_sources,
      formal_MPPI_score_source_sha256=a.score_sha,
      framework_manifest_sha256=sha(Path(a.framework_source)/'source-manifest.json'),
      dataset_manifest_sha256=a.dataset_sha,weak_image_label_manifest_sha256=a.labels_sha,quality_sha256=a.quality_sha,event_manifest_sha256=a.events_sha,
      reward_sidecar_manifest_sha256=a.reward_sha,
      campaign_contract_hashes=campaign_hashes,qat_source_sha256=source_digest,qat_source_files=qat_files,seed=a.seed,
      target_qat_optimizer_updates=target,effective_batch=batch,physical_task_microbatch=a.microbatch,
      ranking_context_microbatch=1,profiles=list(profiles),profile_loss_reduction='equal mean over both profiles on every optimizer update',
      horizon_order=[1,5,10],horizon_schedule='roundrobin by common committed update,100 updates per H at300 total',
      ranking_policy=dataclasses.asdict(policy),task_loss_weights=DEFAULT_WEIGHTS,teacher_consistency_weight=1.,ranking_weight=1.,
      recipes={r:RECIPES[r] for r in recipes},shared_master='OneFP32 parameter vector per recipe shared byFP16/W8A8',
      observation_precision='FP32, including graph when used in current observation',physical_state_and_score_precision='FP32',
      non_neural_arithmetic='Unchanged bound runtime, including existing internalFP64 tiny-QP arithmetic; no profile autocast enters physics',
      FP16_scope='All imagined Linear/GRU GEMMs useFP16 weight/activation casts, outputs/gates/nonlinear operationsFP32',
      W8A8_scope='All imagined Linear/GRU GEMMs use signedW8 per-output-channel(axis0)/A8 per-tensor fake quant; range[-128,127]',
      true_integer_deployment=False,supervision='Complete current/future task objective and RGB-visible event masks; no fitted3D/q posterior or simulator truth',
      calibration_windows_per_H=a.calibration_windows_per_H,
      shared_loss_scaling=dict(initial=1024.,minimum=1.,overflow_backoff=.5,growth=False,
          scope='All recipes/profiles use one common loss scale; unscale FP32 master gradients only once before optimizer commit. Overflow replays the exact pending batch with no optimizer/data-order advance.'),
      future_boundary='Every imagined trajectory completes before detached future-posterior targets; ranking has no future-image input',
      calibration='Exactly the training groups in the frozen campaign contract; identical calibrated initial checkpoint for all recipes; observers frozen during QAT',
      candidate_scoring='Actual full-model imagine, sum discounted predicted task rewardsFP32; same actions and full-H validity for teacher/student; no surrogate score',
      task_invalid_chain='Whole batch rejected at actual failed control; no motion/QAT update',
      ranking_invalid_chain='Batch-global abort temporarily disabled only for real candidates; full-H per-candidate common teacher/student mask remains mandatory',
      counter_semantics='qat_optimizer_steps and totaloptimizer increment per committed paired task update; original float world/perception counts remain unchanged',
      qualification_promoted=False,teacher_float_counts=teacher_counts,train_window_counts={str(h):len(v) for h,v in windows.items()})
  protocol['matched_fixed10_QAT_binding']=dict(teacher=contract['matched_fixed10_teacher_binding'],physical_backend=contract['matched_physical_backend_amendment'],observation='Same unmodified full-model causal observation operator as float joint training; only prediction-only task potential is installed',score_source_sha256=sha(Path(__file__).resolve().parent/'visual_task_potential_v1.py'),teacher_original_formal_flag_not_promoted=True)
  atomic_json(out/'protocol.json',protocol)
  def make_student(state=None):
   model=restore_full_model(payload,runtime_path=a.runtime,runtime_sha256=a.runtime_sha,device=device,backend='tensor')
   prepare_switchable(model,variant_id=payload['training_protocol'].get('variant_id','M0'))
   matched_observer(model)
   if state is not None:model.load_state_dict(state,strict=True)
   if state is None:
    for name in ('scene_qualified','target_marker_qualified','orientation_qualified'):
     if hasattr(model,name):getattr(model,name).fill_(False)
   for param in model.parameters():param.requires_grad_(True)
   return model
  def sample_window(selected,h):return batch_windows([(data.episodes[row],start) for row,start in selected],3,h)
  def check_teacher(window,h):
   if not bool(window['qa'].all()):raise CommonBatchRejected('offline_QA_window_invalid')
   return teacher_bundle(teacher,window,3,h,device,InvalidPhysicalTrainingChain)
  def save_torch(path,obj):
   path=Path(path);temp=path.with_name(path.name+'.tmp');torch.save(obj,temp);temp.replace(path)
  if a.stage=='calibrate':
   if a.initialization:raise ValueError('Calibration creates the common initialization')
   model=make_student().eval();before=master_digest(model);set_precision_profile(model,'W8A8');calibration_mode(model,True)
   protocol.update(logical_model_parameters=sum(p.numel() for p in model.parameters()),resident_parameters_per_package=sum(p.numel() for p in model.parameters()),
      quantized_operator_count=len(model._qat_metadata['quantized_operators']),quantized_operators=model._qat_metadata['quantized_operators'])
   atomic_json(out/'protocol.json',protocol)
   accepted={h:0 for h in windows};records=[];rng=random.Random(a.seed+901);calibration_orders={};calibration_cursors={h:0 for h in windows}
   for h in windows:calibration_orders[h]=list(range(len(windows[h])));rng.shuffle(calibration_orders[h])
   if a.resume:
    saved_calibration=torch.load(a.resume,map_location='cpu',weights_only=True)
    for key in ('teacher_checkpoint_sha256','model_source_manifest_sha256','runtime_manifest_sha256','dataset_manifest_sha256',
        'weak_image_label_manifest_sha256','quality_sha256','event_manifest_sha256','reward_sidecar_manifest_sha256','formal_MPPI_score_source_sha256','campaign_contract_hashes','seed','qat_source_sha256','calibration_windows_per_H'):
     if saved_calibration['protocol'][key]!=protocol[key]:raise ValueError('Calibration resume changed:'+key)
    model.load_state_dict(saved_calibration['state_dict'],strict=True);accepted=saved_calibration['accepted'];records=saved_calibration['records'];calibration_orders=saved_calibration['orders'];calibration_cursors=saved_calibration['cursors']
    if master_digest(model)!=before:raise ValueError('Calibration resumed with different master weights')
    calibration_mode(model,True)
   def save_calibration():
    save_torch(out/'calibration-resume.pt',dict(protocol=protocol,state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
        accepted=accepted,records=records,orders=calibration_orders,cursors=calibration_cursors,actual_qat_optimizer_updates=0))
   save_calibration()
   for h in (1,5,10):
    order=calibration_orders[h]
    while calibration_cursors[h]<len(order):
     if accepted[h]>=a.calibration_windows_per_H or time.monotonic()-started>a.max_seconds:break
     index=order[calibration_cursors[h]];calibration_cursors[h]+=1
     selected=[windows[h][index]];window=sample_window(selected,h);record=dict(H=h,window_index=index,samples=sample_identifiers(data,selected));saved=None
     try:
      check_teacher(window,h)
      saved={n:v.detach().clone() for n,v in model.state_dict().items() if 'fake_quant' in n}
      with torch.no_grad():bundle=teacher_bundle(model,window,3,h,device,InvalidPhysicalTrainingChain)
      accepted[h]+=1;record['accepted']=True
     except CommonBatchRejected as error:
      if saved is not None:model.load_state_dict(saved,strict=False)
      record.update(accepted=False,rejected=str(error),details=error.details)
     records.append(record);save_calibration();status.update(phase='train_only_full_rollout_calibration',calibration_accepted=accepted,current=record);save_status()
   calibration_mode(model,False)
   if master_digest(model)!=before:raise RuntimeError('Calibration changed master weights')
   if any(n<a.calibration_windows_per_H for n in accepted.values()):
    exhausted=any(accepted[h]<a.calibration_windows_per_H and calibration_cursors[h]>=len(calibration_orders[h]) for h in windows)
    atomic_json(out/'calibration-attempts.json',records);status.update(phase='needs_data' if exhausted else 'bounded_incomplete',calibration_accepted=accepted,complete=False,calibration_resume_sha256=sha(out/'calibration-resume.pt'));save_status();return
   scales=scale_report(model,require_calibrated=True)
   initial=dict(architecture=ARCHITECTURE,quantization_architecture='full-task-switchable-master-v1',config=payload['config'],
      state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},training_protocol=payload['training_protocol'],
      float_resume_counts=teacher_counts,qat_training_protocol=protocol,quantization_metadata=model._qat_metadata,
      calibration=dict(records=records,accepted=accepted,scale_report=scales,master_digest=master_digest(model)),actual_qat_optimizer_updates=0)
   save_torch(out/'calibrated-initialization.pt',initial);atomic_json(out/'calibration-attempts.json',records);atomic_json(out/'quantization-scales.json',scales)
   if tensor_digest(teacher.state_dict())!=teacher_digest:raise RuntimeError('Calibration changed frozen teacher')
   status.update(phase='complete',complete=True,actual_qat_optimizer_updates=0,checkpoint_sha256=sha(out/'calibrated-initialization.pt'));save_status();return
  if not a.initialization:raise ValueError('Fit requires the common immutable calibrated initialization')
  initialization=torch.load(a.initialization,map_location='cpu',weights_only=True);initial_sha=sha(a.initialization)
  if initialization.get('actual_qat_optimizer_updates')!=0:raise ValueError('Matched initialization must have zero QAT updates')
  ip=initialization['qat_training_protocol']
  stable=('teacher_checkpoint_sha256','architecture','model_source_manifest_sha256','runtime_manifest_sha256','framework_manifest_sha256',
      'dataset_manifest_sha256','weak_image_label_manifest_sha256','quality_sha256','event_manifest_sha256','reward_sidecar_manifest_sha256','formal_MPPI_score_source_sha256','campaign_contract_hashes','seed','qat_source_sha256')
  for key in stable:
   if ip[key]!=protocol[key]:raise ValueError('Calibrated initialization binding changed:'+key)
  models={r:make_student(initialization['state_dict']) for r in recipes}
  for m in models.values():calibration_mode(m,False)
  if len({tensor_digest(m.state_dict()) for m in models.values()})!=1:raise RuntimeError('Recipe initialization differs')
  visual=('vision.','visibility_head.','orientation_head.','node_roi_project.','edge_roi_project.')
  optimizers={r:torch.optim.AdamW([dict(params=[p for n,p in m.named_parameters() if not n.startswith(visual)],lr=1e-5),
      dict(params=[p for n,p in m.named_parameters() if n.startswith(visual)],lr=1e-6)],weight_decay=1e-4) for r,m in models.items()}
  for opt in optimizers.values():opt.zero_grad(set_to_none=True)
  rng=random.Random(a.seed+1009);candidate_rng=torch.Generator().manual_seed(a.seed+73001)
  orders={h:[] for h in windows};cursors={h:0 for h in windows};epochs={h:0 for h in windows};actual=0;attempts=0;pending=None;committed=[];loss_scale=1024.;loss_scale_backoffs=0
  profile_counts={r:{p:0 for p in profiles} for r in recipes};rank_support={r:dict(optimizer_updates_with_rank_pairs=0,trained_pairs_seen=0,optimizer_updates_with_nonzero_rank_gradient=0) for r in recipes}
  mechanism_counts={r:dict(physics_valid_windows=0,physics_valid_controls=0,finger_near_offsets=0,
      event_positive=[[0]*3 for _ in range(3)],event_negative=[[0]*3 for _ in range(3)],event_unknown=[[0]*3 for _ in range(3)]) for r in recipes}
  protocol.update(initialization_sha256=initial_sha,optimizer='AdamW',learning_rate=1e-5,visual_learning_rate=1e-6,weight_decay=1e-4,
      logical_model_parameters=sum(p.numel() for p in teacher.parameters()),resident_parameters_per_package={r:sum(p.numel() for p in m.parameters()) for r,m in models.items()},
      training_resident_packages=['frozen_teacher']+recipes,not_a_latency_benchmark=True,
      transaction='Recipes/profile/components accumulate without steps; commit all recipes together only after complete finite whole-task batches. Invalid batch discards every recipe gradient.',
      pending_resume='Component cursor, common sampled windows/actions, every pending gradient, optimizer/sampler/RNG state persisted between bounded blocks')
  if a.resume:
   old=torch.load(a.resume,map_location='cpu',weights_only=True)
   for key in stable+('initialization_sha256','recipes','physical_task_microbatch','effective_batch','ranking_policy'):
    if old['qat_training_protocol'][key]!=protocol[key]:raise ValueError('QAT resume binding changed:'+key)
   for r in recipes:
    models[r].load_state_dict(old['models'][r],strict=True);optimizers[r].load_state_dict(old['optimizers'][r])
    for name,param in models[r].named_parameters():
     grad=old['pending_gradients'][r].get(name)
     if grad is not None:param.grad=grad.to(param)
   resume=old['resume'];actual=resume['actual'];attempts=resume['attempts'];pending=resume['pending'];orders=resume['orders'];cursors=resume['cursors'];epochs=resume['epochs'];committed=resume['committed'];profile_counts=resume['profile_counts'];rank_support=resume['rank_support'];mechanism_counts=resume['mechanism_counts']
   loss_scale=resume['loss_scale'];loss_scale_backoffs=resume['loss_scale_backoffs']
   rng.setstate(resume['sampler_rng']);candidate_rng.set_state(resume['candidate_rng']);torch.set_rng_state(resume['torch_rng'])
   if a.device=='cuda' and resume['cuda_rng'] is not None:torch.cuda.set_rng_state_all(resume['cuda_rng'])
  if any(int(m.qat_optimizer_steps)!=actual for m in models.values()):raise RuntimeError('QAT actual counter/resume metadata mismatch')
  atomic_json(out/'protocol.json',protocol)
  def checkpoint():
   save_torch(out/'paired-resume.pt',dict(qat_training_protocol=protocol,models={r:{k:v.detach().cpu() for k,v in m.state_dict().items()} for r,m in models.items()},
      optimizers={r:o.state_dict() for r,o in optimizers.items()},pending_gradients={r:{n:p.grad.detach().cpu() for n,p in m.named_parameters() if p.grad is not None} for r,m in models.items()},
      resume=dict(actual=actual,attempts=attempts,pending=pending,orders=orders,cursors=cursors,epochs=epochs,committed=committed,
          profile_counts=profile_counts,rank_support=rank_support,mechanism_counts=mechanism_counts,loss_scale=loss_scale,loss_scale_backoffs=loss_scale_backoffs,
          sampler_rng=rng.getstate(),candidate_rng=candidate_rng.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if a.device=='cuda' else None)))
  def export_recipe(r):
   m=models[r];save_torch(out/(r+'-checkpoint.pt'),dict(architecture=ARCHITECTURE,quantization_architecture='full-task-switchable-master-v1',config=payload['config'],
      state_dict={k:v.detach().cpu() for k,v in m.state_dict().items()},training_protocol=payload['training_protocol'],qat_training_protocol=protocol,
      quantization_metadata=m._qat_metadata,actual_qat_optimizer_updates=actual,profile_updates=profile_counts[r],ranking_support=rank_support[r],mechanism_counts=mechanism_counts[r],
      shared_loss_scale=loss_scale,loss_scale_backoffs=loss_scale_backoffs,
      common_committed_sample_ledger=committed,initialization_sha256=initial_sha,teacher_checkpoint_sha256=a.teacher_sha,scale_report=scale_report(m)))
  checkpoint();bundle=None
  with (out/'training.jsonl').open('a') as log:
   while actual<target and time.monotonic()-started<a.max_seconds:
    if pending is None:
     h=(1,5,10)[actual%3];selected=[]
     for _ in range(batch):
      if cursors[h]>=len(orders[h]):orders[h]=list(range(len(windows[h])));rng.shuffle(orders[h]);cursors[h]=0;epochs[h]+=1
      selected.append(windows[h][orders[h][cursors[h]]]);cursors[h]+=1
     attempts+=1;window=sample_window(selected,h);actions=window['raw']['actions'][3:3+h].transpose(0,1)
     candidates=candidate_actions(actions,candidate_rng,policy).cpu()
     pending=dict(H=h,selected=selected,candidates=candidates,cursor=0,components=component_plan(recipes,profiles,batch,a.microbatch),records=[],attempt=attempts,
          samples=sample_identifiers(data,selected),candidate_actions_sha256=tensor_digest({'actions':candidates}))
     bundle=None;checkpoint()
    try:
     h=pending['H'];selected=pending['selected'];window=sample_window(selected,h)
     if bundle is None:bundle=check_teacher(window,h)
     for index in range(pending['cursor'],len(pending['components'])):
      if time.monotonic()-started>=a.max_seconds:break
      part=pending['components'][index];r=part['recipe'];profile=part['profile'];start,end=part['start'],part['end']
      status.update(phase='full_task_or_candidate_backward',actual_qat_optimizer_updates={r:actual for r in recipes},H=h,current_component=part,
          current_samples=pending['samples'],pending_component_cursor=index,attempts=attempts);save_status()
      if part['kind']=='task':
       tp=select_rows(bundle['prediction'],slice(start,end));chosen=[(data.episodes[row],s) for row,s in selected[start:end]]
       row=backward_task(models[r],r,profile,chosen,teacher,tp,3,h,device,(end-start)/(batch*len(profiles)),consistency_weight=1.,InvalidChain=InvalidPhysicalTrainingChain,loss_scale=loss_scale)
      else:
       chosen=[(data.episodes[selected[start][0]],selected[start][1])]
       row=backward_ranking(models[r],r,profile,chosen,teacher,bundle,start,pending['candidates'],3,h,device,1/(batch*len(profiles)),policy,InvalidPhysicalTrainingChain,loss_scale=loss_scale)
      finite_gradient_evidence(models[r],scaled=True);pending['records'].append(row);pending['cursor']=index+1;checkpoint()
     if pending['cursor']<len(pending['components']):break
     for model in models.values():
      for param in model.parameters():
       if param.grad is not None:param.grad.div_(loss_scale)
     evidence={r:finite_gradient_evidence(m) for r,m in models.items()};before={r:{n:p.detach().clone() for n,p in m.named_parameters()} for r,m in models.items()}
     for m in models.values():torch.nn.utils.clip_grad_norm_(m.parameters(),10.)
     # Every recipe has passed every component before ANY optimizer executes.
     for opt in optimizers.values():opt.step()
     for r,m in models.items():
      if any(not bool(torch.isfinite(p).all()) for p in m.parameters()):raise RuntimeError('Nonfinite committed parameters; previous paired-resume remains the recoverable transaction')
      for name,param in m.named_parameters():
       entry=evidence[r][name.split('.')[0]];entry['changed_tensors']=entry.get('changed_tensors',0)+int(not torch.equal(before[r][name],param.detach()))
      m.optimizer_steps.add_(1);m.qat_optimizer_steps.add_(1)
      if int(m.world_optimizer_steps)!=teacher_counts['float_world_optimizer_steps']:raise RuntimeError('QAT overwrote float motion counter')
      for profile in profiles:profile_counts[r][profile]+=1
      pairs=sum(row.get('trained_pairs',0) for row in pending['records'] if row['recipe']==r)
      rank_support[r]['trained_pairs_seen']+=pairs;rank_support[r]['optimizer_updates_with_rank_pairs']+=int(pairs>0)
      rank_support[r]['optimizer_updates_with_nonzero_rank_gradient']+=int(any(row.get('ranking_numerical_gradient_nonzero_groups') for row in pending['records'] if row['recipe']==r))
      for row in pending['records']:
       if row['recipe']!=r or row['kind']!='task':continue
       mc=mechanism_counts[r]
       for key in ('physics_valid_windows','physics_valid_controls'):mc[key]+=row[key]
       mc['finger_near_offsets']+=row['teacher_finger_near_offsets']
       for key in ('event_positive','event_negative','event_unknown'):
        for i in range(3):
         for j in range(3):mc[key][i][j]+=row['actual_'+key][i][j]
      optimizers[r].zero_grad(set_to_none=True)
     actual+=1;update=dict(attempt=pending['attempt'],actual_paired_optimizer_updates=actual,H=h,samples=pending['samples'],candidate_actions_sha256=pending['candidate_actions_sha256'],
       candidate_actions=pending['candidates'].tolist(),components=pending['records'],evidence=evidence,matched_data_and_candidate_order=True,elapsed_s=time.monotonic()-started)
     committed.append(dict(update=actual,H=h,samples=pending['samples'],candidate_actions_sha256=pending['candidate_actions_sha256']))
     log.write(json.dumps(update)+'\n');log.flush();pending=None;bundle=None;checkpoint()
     if actual==1 or actual%25==0 or actual==target:
      for r in recipes:export_recipe(r)
     status.update(phase='paired_optimizer_committed',actual_qat_optimizer_updates={r:actual for r in recipes},profile_updates=profile_counts,rank_support=rank_support);save_status()
    except ScaledGradientOverflow as error:
     if loss_scale<=1:raise RuntimeError('QAT gradient overflow at unit loss scale; no optimizer committed') from error
     loss_scale*=.5;loss_scale_backoffs+=1
     for opt in optimizers.values():opt.zero_grad(set_to_none=True)
     pending['cursor']=0;pending['records']=[]
     log.write(json.dumps(dict(attempt=pending['attempt'],loss_scale_backoff=loss_scale,reason=str(error),same_pending_samples_replayed=True,actual_optimizer_updates=actual))+'\n');log.flush()
     checkpoint();status.update(phase='shared_loss_scale_backoff',loss_scale=loss_scale,loss_scale_backoffs=loss_scale_backoffs);save_status()
    except CommonBatchRejected as error:
     record=dict(attempt=pending['attempt'],H=pending['H'],samples=pending['samples'],rejected_for_every_recipe=str(error),details=error.details,
          candidate_actions_sha256=pending['candidate_actions_sha256'],candidate_actions=pending['candidates'].tolist(),
          already_computed_components=len(pending['records']),actual_paired_optimizer_updates=actual)
     log.write(json.dumps(record)+'\n');log.flush()
     for r,opt in optimizers.items():opt.zero_grad(set_to_none=True)
     pending=None;bundle=None;checkpoint();status.update(phase='common_batch_rejected',last_rejection=record);save_status()
   checkpoint()
  for r in recipes:export_recipe(r)
  if tensor_digest(teacher.state_dict())!=teacher_digest:raise RuntimeError('Frozen full teacher changed')
  support_ready={r:dict(event_known=[[mechanism_counts[r]['event_positive'][i][j]+mechanism_counts[r]['event_negative'][i][j]>0 for j in range(3)] for i in range(3)],
      event_positive_available=[[mechanism_counts[r]['event_positive'][i][j]>0 for j in range(3)] for i in range(3)],
      finger_near_available=mechanism_counts[r]['finger_near_offsets']>0,
      ranking_non_tie_and_gradient=(not RECIPES[r]['ranking']) or (rank_support[r]['trained_pairs_seen']>0 and rank_support[r]['optimizer_updates_with_nonzero_rank_gradient']>0)) for r in recipes}
  mechanisms_complete=all(v['ranking_non_tie_and_gradient'] and all(all(row) for row in v['event_known']) and ((not RECIPES[r]['consistency']) or v['finger_near_available']) for r,v in support_ready.items())
  status.update(phase='complete' if actual==target else 'bounded_incomplete',complete=actual==target,mechanism_support_complete=mechanisms_complete,training_complete_is_not_mechanism_validation=True,task_optimizer_budget_complete=actual==target,actual_qat_optimizer_updates={r:actual for r in recipes},
      profile_updates=profile_counts,rank_support=rank_support,mechanism_counts=mechanism_counts,mechanism_readiness=support_ready,pending_component_cursor=None if pending is None else pending['cursor'],
      shared_loss_scale=loss_scale,loss_scale_backoffs=loss_scale_backoffs,
      paired_resume_sha256=sha(out/'paired-resume.pt'),checkpoint_sha256={r:sha(out/(r+'-checkpoint.pt')) for r in recipes},qualification_promoted=False);save_status()
 except BaseException as error:status.update(phase='failed',error=repr(error),traceback=traceback.format_exc());save_status();raise
 finally:
  if lease is not None:
   import fcntl
   fcntl.flock(lease,fcntl.LOCK_UN);lease.close()

if __name__=='__main__':main()
