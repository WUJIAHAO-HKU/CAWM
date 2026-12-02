"""Publish immutable trained exports to the exclusive native evaluation queue."""
from pathlib import Path
import hashlib,json,shlex,time,traceback
from transfer_public_targets import connection,mkdir,read
from transfer_completed_native import execute,copy
H=Path(__file__).resolve().parent
A='/opt/qawm-contact/round11/full-task-fixed10-matched-v1'
N='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
cache=set();deadline=time.time()+7*24*3600;all_results_complete=False
def status(**v):(H/'FIXED10_EVALUATION_RELAY_STATUS.json').write_text(json.dumps(dict(v,epoch=time.time()),indent=2),encoding='utf-8')
def relay_once():
 global all_results_complete
 c=connection('10.103.9.37',50791);n=connection('219.223.181.7',25118);s=c.open_sftp();ns=n.open_sftp()
 try:
  # Copy the prespecified experiment contract before any heldout outcome.
  contract=read(s,A+'/CAMPAIGN_CONTRACT.json');raw=json.dumps(contract,indent=2).encode()
  path=N+'/CAMPAIGN_CONTRACT.json'
  try:existing=ns.open(path,'rb').read()
  except OSError:existing=None
  if existing is not None and existing!=raw:raise RuntimeError('Native fixed10 campaign contract is immutable')
  if existing is None:
   with ns.open(path,'wb') as f:f.write(raw)
  contract_sha=hashlib.sha256(raw).hexdigest()
  actual=[];native_base=read(ns,N+'/BASE_PLAN.json')
  for variant in ['M0','A2','A3','A1']:
   for stage,progress,minimum in [(1,True,10),(1,True,50),(1,False,100),(5,True,10),(5,False,100),(10,True,10),(10,False,100)]:
    tag=variant+'-H'+str(stage)+('-U'+str(minimum) if progress else '')
    if tag in cache:continue
    src=A+'/exports/'+variant+'/H'+str(stage)+('-progress'+str(minimum) if progress else '')
    try:export=read(s,src+'/EXPORT.json')
    except OSError:continue
    root=N+'/jobs/'+tag
    try:committed=read(ns,root+'/plan.json')
    except OSError:committed=None
    if committed is not None:
     if committed['checkpoint']['sha256']!=export['checkpoint']['sha256']:
      raise RuntimeError('A committed evaluation job is immutable; use a new version for changed weights')
     # A revised base applies only to future exports. Existing jobs retain
     # their frozen package; never rewrite an active/historical plan.
     with ns.open(committed['package']['path']+'/source-manifest.json','rb') as f:
      if hashlib.sha256(f.read()).hexdigest()!=committed['package']['sha256']:
       raise RuntimeError('Frozen historical package manifest changed')
     cache.add(tag);continue
    mkdir(ns,root)
    summary=r'''from pathlib import Path
import torch,json
p=torch.load(Path(CKPT),map_location='cpu',weights_only=True)
state=p['state_dict']
print(json.dumps(dict(actual_phase_updates=p['resume']['phase_updates'],
world_optimizer_steps=int(state['world_optimizer_steps']),
global_qualification_flags={k:bool(v) for k,v in state.items() if '.' not in k and v.dtype==torch.bool and v.numel()==1})))'''.replace('Path(CKPT)','Path('+repr(export['checkpoint']['path'])+')')
    counters=json.loads(execute(c,"env OMP_NUM_THREADS=1 /opt/qawm-contact/envs/train/bin/python -c "+shlex.quote(summary),timeout=30))
    target=root+'/checkpoint.pt';transferred=copy(s,ns,export['checkpoint']['path'],target)
    with ns.open(root+'/export-source.json','w') as f:f.write(json.dumps(export,indent=2))
    receipt=dict(scope='fixed10_actual_trained_stage',variant_id=variant,training_episodes=10,trained_horizon=stage,
     interim_training_progress=progress,
     snapshot_sha256=export['snapshot_sha256'],checkpoint_sha256=export['checkpoint']['sha256'],
     logical_parameters=export['logical_parameters'],**counters)
    # Flags are read from the exact checkpoint, never promoted here.
    with ns.open(root+'/training-receipt.json','w') as f:f.write(json.dumps(receipt,indent=2))
    code=r'''from pathlib import Path
import json,hashlib,time
D=Path(__DEST__);job=D/'jobs'/__TAG__;stage=__STAGE__;variant=__VARIANT__;progress=__PROGRESS__
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
plan=json.loads((D/'BASE_PLAN.json').read_text());receipt=json.loads((job/'training-receipt.json').read_text())
assert sha(job/'checkpoint.pt')==receipt['checkpoint_sha256']
contract=json.loads((D/'CAMPAIGN_CONTRACT.json').read_text());final=stage==10 and not progress
split='final_test' if final else 'development';kind='final' if final else 'development'
plan.update(variant=variant,deployment_id=variant,trained_horizon=stage,checkpoint=bind(job/'checkpoint.pt'),
 frozen_training_receipt=bind(job/'training-receipt.json'),diagnostic_execution_receipt=bind(job/'training-receipt.json'),fixed10_campaign_contract=bind(D/'CAMPAIGN_CONTRACT.json'),
 split=split,episode_seeds=contract['test_seeds'] if final else contract['development_seeds'],
 reset_catalogue=bind(D/(kind+'-reset-catalogue.json')),reset_contract=bind(D/(kind+'-reset-contract.json')),
 executor_agreement_receipt=str(job/'FIRST_EXECUTOR_AGREEMENT.json'),prediction_mode='hybrid',interim_training_progress=progress,
 per_trial_hard_timeout_s=21600,full_training_stage_complete=final,
 training_scope='Actual new-data updates from frozen10 episodes; inherited pretraining separately disclosed')
pending=job/'plan.pending';pending.write_text(json.dumps(plan,indent=2));pending.replace(job/'plan.json')
print(json.dumps(dict(tag=__TAG__,checkpoint=plan['checkpoint'],actual_phase_updates=receipt['actual_phase_updates'],epoch=time.time())))
'''.replace('__DEST__',repr(N)).replace('__TAG__',repr(tag)).replace('__STAGE__',str(stage)).replace('__VARIANT__',repr(variant)).replace('__PROGRESS__',repr(progress))
    compile(code,'publish-fixed10-plan.py','exec')
    result=json.loads(execute(n,'python3 -c '+shlex.quote(code),timeout=20));cache.add(tag);actual.append(result)
  try:
   results=read(ns,N+'/PAIRED_RESULTS.json')
   (H/'FIXED10_ACTUAL_PAIRED_RESULTS.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
   completed=[r for r in results.get('rows',[]) if r.get('split')=='final_test' and r.get('all_assigned_complete')]
   all_results_complete=len(completed)==4
  except OSError:completed=[]
  evaluation=read(ns,N+'/EVALUATION_STATUS.json')
  (H/'FIXED10_LIVE_EVALUATION_STATUS.json').write_text(json.dumps(evaluation,indent=2),encoding='utf-8')
  status(phase='publishing_checkpoints_and_monitoring_paired_results',published=sorted(cache),new_exports=actual,
   completed_final_variants=[r['variant'] for r in completed],evaluation_phase=evaluation.get('phase'))
 finally:s.close();ns.close();c.close();n.close()
if __name__=='__main__':
 while time.time()<deadline:
  try:relay_once()
  except Exception as e:status(phase='relay_retry_after_error',error=repr(e),traceback=traceback.format_exc(),published=sorted(cache))
  if all_results_complete:status(phase='fixed10_main_and_three_ablations_paired_results_complete',published=sorted(cache));break
  time.sleep(20)
