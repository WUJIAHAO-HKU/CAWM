"""Relay exact corrected-backend checkpoints, never promote completion counters."""
from pathlib import Path
import hashlib,json,shlex,time,traceback,os
from transfer_public_targets import connection,mkdir,read
from transfer_completed_native import execute,copy
H=Path(__file__).resolve().parent
A='/opt/qawm-contact/round11/fixed10-grasp-repaired-v2'
N='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
cache=set()
def status(**v):
 p=H/'REPAIRED_TRAINING_RELAY_V24.json';q=p.with_suffix('.pending');q.write_text(json.dumps(dict(v,pid=os.getpid(),epoch=time.time()),indent=2),encoding='utf-8');q.replace(p)
def relay_once():
 c=connection('10.103.9.37',50791);n=connection('219.223.181.7',25118);s=c.open_sftp();ns=n.open_sftp();new=[]
 try:
  protocol=read(s,A+'/REPAIRED_TRAINING_PROTOCOL.json')
  for variant in ['M0','A2','A3','A1']:
   for stage,progress in [(1,True),(5,True),(10,True),(1,False),(5,False),(10,False)]:
    tag=variant+'-synchronous-H'+str(stage)+('-U10' if progress else '')
    if tag in cache:continue
    src=A+'/exports/'+variant+'/H'+str(stage)+('-progress10' if progress else '')
    try:export=read(s,src+'/EXPORT.json')
    except OSError:continue
    root=N+'/jobs/'+tag
    try:committed=read(ns,root+'/plan.json')
    except OSError:committed=None
    if committed is not None:
     if committed['checkpoint']['sha256']!=export['checkpoint']['sha256']:raise RuntimeError('Immutable repaired job changed')
     cache.add(tag);continue
    # Read optimizer buffers from exactly the checkpoint that will be transferred.
    summary=r'''import torch,json
p=torch.load(CKPT,map_location='cpu',weights_only=True);state=p['state_dict']
print(json.dumps(dict(actual_phase_updates=p['resume']['phase_updates'],world_optimizer_steps=int(state['world_optimizer_steps']),
global_qualification_flags={k:bool(v) for k,v in state.items() if '.' not in k and v.dtype==torch.bool and v.numel()==1})))'''.replace('CKPT',repr(export['checkpoint']['path']))
    counters=json.loads(execute(c,'env OMP_NUM_THREADS=1 /opt/qawm-contact/envs/train/bin/python -c '+shlex.quote(summary),timeout=45))
    if counters['actual_phase_updates']!=export['actual_new_data_phase_updates']:raise RuntimeError('Export/checkpoint counters differ')
    mkdir(ns,root);digest=copy(s,ns,export['checkpoint']['path'],root+'/checkpoint.pt')
    if digest!=export['checkpoint']['sha256']:raise RuntimeError('Checkpoint transfer hash mismatch')
    provenance=dict(source_backend=protocol['source_backend'],actual_phase_updates=counters['actual_phase_updates'],
     same10_episodes=True,visual_auxiliary_updates_separate=48,pretraining_lineage=export['pretraining_lineage'])
    receipt=dict(scope='fixed10_corrected_backend_actual_trained_stage',variant_id=variant,training_episodes=10,trained_horizon=stage,
     interim_training_progress=progress,snapshot_sha256=export['snapshot_sha256'],checkpoint_sha256=digest,
     logical_parameters=export['logical_parameters'],repaired_training_provenance=provenance,**counters)
    for name,value in [('training-receipt.json',receipt),('export-source.json',export)]:
     with ns.open(root+'/'+name,'w') as f:f.write(json.dumps(value,indent=2))
    code=r'''from pathlib import Path
import json,hashlib,time
D=Path(DEST);job=D/'jobs'/TAG;stage=STAGE;variant=VARIANT;progress=PROGRESS
read=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();bind=lambda p:dict(path=str(p),sha256=sha(p))
plan=read(D/'REPAIRED_BASE_PLAN_V24.json');receipt=read(job/'training-receipt.json');assert sha(job/'checkpoint.pt')==receipt['checkpoint_sha256']
contract=read(D/'CAMPAIGN_CONTRACT.json');final=stage==10 and not progress;kind='final' if final else 'development'
if final:assert all(receipt['actual_phase_updates']['H'+str(k)]==100 for k in [1,5,10])
plan.update(variant=variant,deployment_id=variant,trained_horizon=stage,checkpoint=bind(job/'checkpoint.pt'),
 frozen_training_receipt=bind(job/'training-receipt.json'),diagnostic_execution_receipt=bind(job/'training-receipt.json'),
 split='final_test' if final else 'development',episode_seeds=contract['test_seeds'] if final else contract['development_seeds'],
 reset_catalogue=bind(D/(kind+'-reset-catalogue.json')),reset_contract=bind(D/(kind+'-reset-contract.json')),
 executor_agreement_receipt=str(job/'FIRST_EXECUTOR_AGREEMENT.json'),prediction_mode='hybrid',interim_training_progress=progress,
 per_trial_hard_timeout_s=21600,full_training_stage_complete=final,repaired_training_provenance=receipt['repaired_training_provenance'])
p=job/'plan.pending';p.write_text(json.dumps(plan,indent=2));p.replace(job/'plan.json')
print(json.dumps(dict(tag=TAG,checkpoint=plan['checkpoint'],actual_phase_updates=receipt['actual_phase_updates'],final_test=final,epoch=time.time())))
'''
    replacements=dict(DEST=repr(N),TAG=repr(tag),STAGE=str(stage),VARIANT=repr(variant),PROGRESS=repr(progress))
    code=__import__('re').sub(r'\b(DEST|TAG|STAGE|VARIANT|PROGRESS)\b',lambda m:replacements[m[0]],code)
    compile(code,'publish-repaired-trained-checkpoint.py','exec')
    result=json.loads(execute(n,'python3 -c '+shlex.quote(code),timeout=20));new.append(result);cache.add(tag)
  owner=read(ns,N+'/EVALUATION_STATUS.json')
  status(phase='relaying_repaired_actual_checkpoints',published=sorted(cache),new=new,native_job=owner.get('job'),native_phase=owner.get('phase'))
 finally:s.close();ns.close();c.close();n.close()
if __name__=='__main__':
 if '--once' in __import__('sys').argv:relay_once()
 else:
  deadline=time.time()+7*86400
  while time.time()<deadline:
   try:relay_once()
   except Exception as e:status(phase='retry_after_error',error=repr(e),traceback=traceback.format_exc(),published=sorted(cache))
   time.sleep(30)
