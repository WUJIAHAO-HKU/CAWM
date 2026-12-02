"""Relay immutable actual QAT/PTQ states and publish matched native plans."""
from pathlib import Path
import hashlib,json,os,posixpath,shlex,time,traceback
from transfer_public_targets import connection,mkdir,read
from transfer_completed_native import copy,execute

HERE=Path(__file__).resolve().parent
A='/opt/qawm-contact/round11/fixed10-grasp-repaired-v2/QAT-fixed10-v44'
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'

def save(**v):
 from controller_status_io_v72 import atomic_json
 atomic_json(HERE/'QAT_DEPLOYMENT_RELAY_V93.json',dict(v,pid=os.getpid(),epoch=time.time()))

def put_json(sftp,path,value):
 mkdir(sftp,posixpath.dirname(path))
 with sftp.open(path,'w') as stream:stream.write(json.dumps(value,indent=2)+'\n')

def cycle():
 a=connection('10.103.9.37',50791);n=connection('219.223.181.7',25118)
 sa=a.open_sftp();sn=n.open_sftp()
 try:
  active=read(sa,A+'/ACTIVE_QAT_BINDING.json');prepared=read(sa,active['active_prepared']['path'])
  source=active['source'];manifest=read(sa,source['path']+'/source-manifest.json')
  native_source=S+'/QAT-staging/source-'+source['sha256'][:16]
  try:committed=read(sn,native_source+'/SOURCE_TRANSFER_COMPLETE.json')
  except OSError:committed=None
  if committed is None:
   for name in list(manifest['files'])+['source-manifest.json']:
    if posixpath.basename(name)!=name:raise RuntimeError('Unexpected source member')
    digest=copy(sa,sn,source['path']+'/'+name,native_source+'/'+name)
    if name=='source-manifest.json':assert digest==source['sha256']
    else:assert digest==manifest['files'][name]
   put_json(sn,native_source+'/SOURCE_TRANSFER_COMPLETE.json',dict(source_sha256=source['sha256'],actual_code_only=True,epoch=time.time()))
  staged=read(sa,A+'/DEPLOYMENT_EXPORTS.json');new=[];published=[]
  for recipe,export in staged.get('exports',{}).items():
   if recipe not in ['PTQ','ordinary','contact']:raise RuntimeError('Unexpected registered recipe')
   target=S+'/QAT-staging/'+recipe
   try:old=read(sn,target+'/EXPORT.json')
   except OSError:old=None
   if old is not None:
    if old['checkpoint']['sha256']!=export['checkpoint']['sha256']:raise RuntimeError('Immutable QAT export changed')
   else:
    digest=copy(sa,sn,export['checkpoint']['path'],target+'/checkpoint.pt')
    assert digest==export['checkpoint']['sha256']
    put_json(sn,target+'/EXPORT.json',export);new.append(recipe)
   for profile in ['FP16','W8A8']:
    tag='M0-'+('PTQ' if recipe=='PTQ' else 'QAT-'+recipe)+'-'+profile+'-H10'
    J=S+'/jobs/'+tag
    try:plan=read(sn,J+'/plan.json')
    except OSError:plan=None
    if plan is not None:
     assert plan['checkpoint']['sha256']==export['checkpoint']['sha256']
     unified=read(sn,S+'/ACTIVE_EVALUATION_FAMILY.json')
     assert plan['package']==unified['package'],'Unassigned plan needs explicit static-package migration'
     assert plan['declared_tool_static_constraint']==unified['static_constraint']
     published.append(tag);continue
    put_json(sn,J+'/DEVELOPMENT_SUPERSEDED.json',dict(schema='qawm-quantized-deployment-waiting-float-cohort-v73',
     phase='queued_until_completed_registered_float_cohort',not_an_experiment_discard=True,epoch=time.time()))
    receipt=dict(scope='registered_fixed10_measured_QAT_or_PTQ',variant_id='M0',training_episodes=10,trained_horizon=10,
     interim_training_progress=False,snapshot_sha256='0f8d5cb542d58be49687c50bf6c221dd1dbfbb8f83a425efb6aad284ac112b17',
     checkpoint_sha256=export['checkpoint']['sha256'],logical_parameters=export['logical_parameters'],
     actual_phase_updates=export['actual_float_phase_updates'],world_optimizer_steps=export['world_optimizer_steps'],
     global_qualification_flags=export['global_qualification_flags'],quantization_recipe=recipe,
     actual_qat_optimizer_updates=export['actual_qat_optimizer_updates'],profile_updates=export['profile_updates'])
    put_json(sn,J+'/training-receipt.json',receipt)
    code=r'''from pathlib import Path
import hashlib,json,time
S=Path(SPATH);J=S/'jobs'/TAG;F=Path(json.loads((S/'ACTIVE_EVALUATION_FAMILY.json').read_text())['path'])
read=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
export=read(S/'QAT-staging'/RECIPE/'EXPORT.json');receipt=read(J/'training-receipt.json')
assert sha(S/'QAT-staging'/RECIPE/'checkpoint.pt')==receipt['checkpoint_sha256']
plan=read(F/'BASE_PLAN.json');package=read(S/'ACTIVE_EVALUATION_FAMILY.json')['package']
for key in ['package','development_source']:plan[key]=package
for key in ['policy','diagnostic_policy']:plan[key]=bind(Path(package['path'])/'diagnostic_policy.py')
plan['visual_task_potential']['source']=bind(Path(package['path'])/'visual_task_potential_v1.py')
contract=read(F/'CAMPAIGN_CONTRACT.json');budget=dict(plan['budget'],profile=PROFILE)
plan.update(variant='M0',deployment_id=TAG,checkpoint=bind(S/'QAT-staging'/RECIPE/'checkpoint.pt'),
 frozen_training_receipt=bind(J/'training-receipt.json'),diagnostic_execution_receipt=bind(J/'training-receipt.json'),
 split='final_test',episode_seeds=contract['test_seeds'],budget=budget,
 reset_catalogue=bind(F/'final-reset-catalogue.json'),reset_contract=bind(F/'final-reset-contract.json'),
 executor_agreement_receipt=str(J/'FIRST_EXECUTOR_AGREEMENT.json'),trained_horizon=10,interim_training_progress=False,
 full_training_stage_complete=True,quantization=dict(recipe=RECIPE,profile=PROFILE,
 source=dict(path=QSOURCE,sha256=QSHA),teacher_checkpoint_sha256=export['teacher_checkpoint']['sha256'],
 actual_qat_optimizer_updates=export['actual_qat_optimizer_updates'],true_integer_engine=False),
 execution_scope='Matched registered fixed10 QAT/PTQ neural-precision comparison; W8A8 arithmetic emulation explicitly disclosed')
# Existing formal owner requires the actual float training/backend provenance.
plan['repaired_training_provenance']=read(S/'jobs/M0-synchronous-H10/plan.json')['repaired_training_provenance']
p=J/'plan.pending';p.write_text(json.dumps(plan,indent=2)+'\n');p.replace(J/'plan.json')
print(json.dumps(dict(tag=TAG,checkpoint=plan['checkpoint'],profile=PROFILE,recipe=RECIPE,epoch=time.time())))
'''
    values=dict(SPATH=repr(S),TAG=repr(tag),RECIPE=repr(recipe),PROFILE=repr(profile),QSOURCE=repr(native_source),QSHA=repr(source['sha256']))
    import re
    code=re.sub(r'\b(SPATH|TAG|RECIPE|PROFILE|QSOURCE|QSHA)\b',lambda m:values[m[0]],code)
    compile(code,'publish-quantized-native-plan-v51.py','exec')
    execute(n,'python3 -c '+shlex.quote(code),timeout=25);published.append(tag)
  save(phase='waiting_actual_exports' if not published else 'measured_exports_staged_and_native_plans_published',
   source=dict(path=native_source,sha256=source['sha256']),new_recipes=new,published=published,
   formal_QAT_success_rate=None,native_precision_execution_not_started_by_relay=True)
 finally:sa.close();sn.close();a.close();n.close()

if __name__=='__main__':
 deadline=time.time()+7*86400
 while time.time()<deadline:
  try:cycle()
  except Exception as e:save(phase='retry',error=repr(e),traceback=traceback.format_exc())
  time.sleep(60)
