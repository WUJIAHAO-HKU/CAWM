from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent;c=connection('10.103.9.37',50791)
try:
 code=r'''from pathlib import Path
import os,sys,json,hashlib,importlib.util,subprocess,time
import torch
torch.set_num_threads(1)
B=Path('/opt/qawm-contact');N=B/'round11/fixed10-grasp-repaired-v2';T=B/'round11/matched-contact-campaign-v5-visual-reference'
sys.path[:0]=[str(T/'source'),str(B/'round11/integrated-release-v7-margin2'),str(B/'source-v4-kernel5')]
from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
spec=importlib.util.spec_from_file_location('remaining_fixed10_variants',N/'ablation_variants.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
src=N/'initializers/M0/checkpoint.pt';parent=torch.load(src,map_location='cpu',weights_only=True);initializers=[]
assert int(parent['state_dict']['world_optimizer_steps'])==320
assert parent['auxiliary_pose_repair']['actual_visual_optimizer_updates']==48
for variant in ['A1','A3']:
 target=N/'initializers'/variant;target.mkdir(parents=True,exist_ok=False)
 payload=torch.load(src,map_location='cpu',weights_only=True);torch.manual_seed(0)
 model=module.build_variant(NativeCubeModelConfig(**payload['config']),variant)
 filtered={k:v for k,v in payload['state_dict'].items() if k in model.state_dict()};model.load_state_dict(filtered,strict=True)
 intervention=dict(schema='explicit-pretrained-ablation-initialization-v1',parent_variant='M0',target_variant=variant,
  definition=module.VARIANTS[variant],source_parent_checkpoint=str(src),source_parent_sha256=sha(src),
  removed_tensor_keys=sorted(set(payload['state_dict'])-set(filtered)),new_target_variant_training_updates=0,
  method='Actual registered variant, strict load of every retained parent tensor; initializer only, not trained ablation evidence')
 payload['state_dict']=model.state_dict();payload['training_protocol']=dict(payload['training_protocol'],variant_id=variant,
  explicit_ablation_initializer=intervention,variant_helper_sha256=sha(N/'ablation_variants.py'),logical_parameters=sum(p.numel() for p in model.parameters()))
 frozen=target/'checkpoint.pt';torch.save(payload,frozen)
 record=dict(initial_checkpoint=str(frozen),sha256=sha(frozen),variant=variant,common_M0_parent=intervention,
   inherited_same_phase_counts=dict(grounding=0,H1=100,H5=10,H10=10),inherited_world_updates=320,
   same_visual_auxiliary_updates=48,auxiliary_episode=202611030002,auxiliary_steps_not_world_updates=True,
   additional_auxiliary_updates_for_this_initializer=0,new_corrected_backend_training_updates=0,formal_result=False)
 save(target/'INITIALIZATION.json',record);initializers.append(record)
owner=(N/'fixed10_interleaved_training_owner.py').read_text()
anchor="gpu=int(sys.argv[1]);variants=['M0'] if gpu==0 else ['A2']"
assert owner.count(anchor)==1
owner=owner.replace(anchor,"gpu=int(sys.argv[1]);variants=['A3'] if gpu==0 else ['A1']")
compile(owner,'remaining-corrected-trainer-v31.py','exec');(N/'remaining_corrected_training_owner_v31.py').write_text(owner)
waiter=r"""from pathlib import Path
import os,sys,json,time,subprocess
B=Path('/opt/qawm-contact');N=Path(__file__).resolve().parent;gpu=int(sys.argv[1]);variant='A3' if gpu==0 else 'A1'
state=N/(variant+'-CORRECTED_QUEUE_V31.json');deadline=time.time()+7*86400
def save(**v):
 v.update(pid=os.getpid(),gpu=gpu,variant=variant,epoch=time.time());p=state.with_suffix('.pending');p.write_text(json.dumps(v,indent=2));p.replace(state)
while time.time()<deadline:
 try:
  status=json.loads((N/('OWNER_GPU'+str(gpu)+'.json')).read_text())
  if status.get('phase')!='all_assigned_fixed10_variants_trained':save(phase='waiting_main_or_pooled_variant_full_budget',active_variant=status.get('variant'),H=status.get('H'));time.sleep(30);continue
  oldpid=status.get('pid');q=Path('/proc')/str(oldpid)/'cmdline'
  if q.exists() and b'fixed10_interleaved_training_owner.py' in q.read_bytes():time.sleep(5);continue
  uuid=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True,timeout=15).strip()
  apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True,timeout=15)
  if any(row.split(',')[0].strip()==uuid for row in apps.splitlines()):save(phase='waiting_GPU_teardown');time.sleep(10);continue
  (N/('MAIN_OWNER_GPU'+str(gpu)+'_COMPLETED_V23.json')).write_text(json.dumps(status,indent=2))
  p=subprocess.Popen([str(B/'envs/train/bin/python'),'-u',str(N/'remaining_corrected_training_owner_v31.py'),str(gpu)],
   env=dict(os.environ,PYTHONPATH=str(B/'source-v4-kernel5')+':'+str(B),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
   cwd=str(B),stdout=(N/(variant+'-corrected-v31.log')).open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
  save(phase='remaining_ablation_training_started',owner_pid=p.pid,main_completed_status_preserved=True);break
 except Exception as e:save(phase='retry',error=repr(e));time.sleep(30)
else:save(phase='bounded_queue_expired')
"""
compile(waiter,'remaining-corrected-queue-v31.py','exec');(N/'remaining_corrected_queue_v31.py').write_text(waiter)
actors=[]
for gpu in [0,1]:
 p=subprocess.Popen([str(B/'envs/train/bin/python'),'-u',str(N/'remaining_corrected_queue_v31.py'),str(gpu)],
   env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),cwd=str(B),
   stdout=(N/('remaining-queue-gpu'+str(gpu)+'-v31.log')).open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
 actors.append(dict(gpu=gpu,pid=p.pid,variant='A3' if gpu==0 else 'A1'))
v=dict(schema='qawm-corrected-remaining-ablation-queue-v31',initializers=initializers,actors=actors,
   full_main_and_A2_training_uninterrupted=True,remaining_ablations_not_yet_trained=True,formal_SR=None,epoch=time.time())
save(N/'REMAINING_ABLATIONS_INITIALIZED_V31.json',v)
doc=B/'source-v4-kernel5/Mini/doc';save(doc/'remaining_corrected_ablations_v31_20261102.json',v)
print(json.dumps(dict(actors=actors,common_initializer_world_updates=320,common_initializer_visual_auxiliary_updates=48,main_training_uninterrupted=True,formal_SR=None)))
'''
 v=json.loads(execute(c,'env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /opt/qawm-contact/envs/train/bin/python -c '+shlex.quote(code),timeout=60))
 (H/'REMAINING_CORRECTED_ABLATIONS_V31.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:c.close()
