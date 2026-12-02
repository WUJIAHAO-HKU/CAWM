"""Export only measured calibration/QAT states; never relabel a training stage."""
from pathlib import Path
import hashlib,json,os,time,traceback
import torch

torch.set_num_threads(1)
Q=Path(__file__).resolve().parent

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,value):
 p=Path(p);temp=p.with_suffix('.pending');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(p)

def export_raw(raw,recipe,prepared,*,paired=None):
 digest=sha(raw);payload=torch.load(raw,map_location='cpu',weights_only=True)
 if sha(raw)!=digest:raise RuntimeError('Source checkpoint changed during read; retry')
 qp=payload['qat_training_protocol'];actual=payload['actual_qat_optimizer_updates']
 if qp['teacher_checkpoint_sha256']!=prepared['teacher']['sha256']:raise RuntimeError('Wrong QAT teacher')
 if qp['dataset_manifest_sha256']!=prepared['data']['dataset']['sha256']:raise RuntimeError('Wrong frozen QAT data')
 if qp['effective_batch']!=4 or qp['target_qat_optimizer_updates']!=300:raise RuntimeError('Registered QAT recipe changed')
 if recipe=='PTQ':
  if actual!=0 or any(payload.get('calibration',{}).get('accepted',{}).get(h,0)<4 for h in [1,5,10]):
   raise RuntimeError('PTQ initialization has no completed train-only calibration')
  profile_updates={'FP16':0,'W8A8':0}
 else:
  if actual!=300 or paired['resume']['actual']!=300:raise RuntimeError('Incomplete QAT cannot export as final')
  if set(payload['state_dict'])!=set(paired['models'][recipe]):raise RuntimeError('Recipe tensor-key mismatch')
  if any(not torch.equal(v,paired['models'][recipe][k]) for k,v in payload['state_dict'].items()):
   raise RuntimeError('Recipe label does not match its paired transaction tensors')
  profile_updates=payload['profile_updates']
  if profile_updates!=paired['resume']['profile_counts'][recipe] or any(profile_updates.get(p)!=300 for p in ['FP16','W8A8']):
   raise RuntimeError('Actual profile update counters disagree')
 state=payload['state_dict'];counts=qp['teacher_float_counts']
 if int(state['qat_optimizer_steps'])!=actual or int(state['world_optimizer_steps'])!=counts['float_world_optimizer_steps']:
  raise RuntimeError('Actual tensor optimizer counters differ')
 if int(state['perception_optimizer_steps'])!=counts['float_grounding_optimizer_steps']:
  raise RuntimeError('QAT changed the float perception counter')
 if int(state['optimizer_steps'])!=counts['float_world_optimizer_steps']+counts['float_grounding_optimizer_steps']+actual:
  raise RuntimeError('Total optimizer counter differs from real float+QAT updates')
 root=Q/'deployment-exports'/recipe;root.mkdir(parents=True,exist_ok=True)
 final=root/'EXPORT.json'
 if final.exists():
  old=read(final)
  if old['raw_checkpoint']['sha256']!=digest:raise RuntimeError('Immutable deployment export source changed')
  return old
 wrapper=dict(payload,qat_recipe=recipe,teacher_checkpoint_sha256=prepared['teacher']['sha256'],
  profile_updates=profile_updates,resume=dict(phase_updates=counts['float_phase_updates']),
  inference_only=True,cannot_resume_training_from_this_wrapper=True,
  raw_training_checkpoint=dict(path=str(raw),sha256=digest))
 path=root/'checkpoint.pt';temporary=root/'checkpoint.pending';torch.save(wrapper,temporary);temporary.replace(path)
 flags={k:bool(v) for k,v in state.items() if '.' not in k and getattr(v,'dtype',None)==torch.bool and v.numel()==1}
 record=dict(schema='qawm-measured-QAT-deployment-export-v50',recipe=recipe,
  checkpoint=dict(path=str(path),sha256=sha(path)),raw_checkpoint=dict(path=str(raw),sha256=digest),
  teacher_checkpoint=prepared['teacher'],actual_qat_optimizer_updates=actual,profile_updates=profile_updates,
  actual_float_phase_updates=counts['float_phase_updates'],world_optimizer_steps=int(state['world_optimizer_steps']),
  logical_parameters=payload['training_protocol']['logical_parameters'],global_qualification_flags=flags,
  data=prepared['data'],quantization_source=dict(path=prepared['source'],sha256=sha(Path(prepared['source'])/'source-manifest.json')),
  ranking_support=payload.get('ranking_support'),mechanism_counts=payload.get('mechanism_counts'),
  same_teacher_and_data=True,original_flags_not_promoted=True,true_integer_engine=False,
  standalone_deployment_and_closed_loop_results_pending=True,epoch=time.time())
 save(final,record);return record

def cycle():
 active=read(Q/'ACTIVE_QAT_BINDING.json');prepared=read(active['active_prepared']['path'])
 if sha(active['active_prepared']['path'])!=active['active_prepared']['sha256']:raise RuntimeError('Active QAT binding changed')
 exports={}
 calibration=Q/'calibration/status.json'
 if calibration.exists() and read(calibration).get('complete'):
  exports['PTQ']=export_raw(Q/'calibration/calibrated-initialization.pt','PTQ',prepared)
 status=Q/'fit/status.json'
 if status.exists():
  v=read(status)
  if v.get('complete') and all(v.get('actual_qat_optimizer_updates',{}).get(r)==300 for r in ['ordinary','contact']):
   paired=torch.load(Q/'fit/paired-resume.pt',map_location='cpu',weights_only=True)
   for recipe in ['ordinary','contact']:exports[recipe]=export_raw(Q/'fit'/(recipe+'-checkpoint.pt'),recipe,prepared,paired=paired)
 value=dict(schema='qawm-QAT-deployment-export-monitor-v50',pid=os.getpid(),epoch=time.time(),
  phase='all_registered_recipe_exports_ready' if len(exports)==3 else 'waiting_actual_calibration_and_QAT_budgets',
  exports=exports,actual_GPU_work_started=False,formal_SR=None)
 save(Q/'DEPLOYMENT_EXPORTS.json',value)
 return value

if __name__=='__main__':
 assert not torch.cuda.is_initialized()
 deadline=time.time()+7*86400
 while time.time()<deadline:
  try:
   value=cycle()
   if len(value['exports'])==3:break
  except Exception as e:save(Q/'DEPLOYMENT_EXPORT_ERROR.json',dict(pid=os.getpid(),epoch=time.time(),error=repr(e),traceback=traceback.format_exc()))
  time.sleep(60)
 assert not torch.cuda.is_initialized()
