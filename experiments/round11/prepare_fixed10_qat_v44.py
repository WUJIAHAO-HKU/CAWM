"""Bind existing paired full-model QAT to the exact completed fixed10 teacher."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
REMOTE=r"""
from pathlib import Path
import hashlib,json,shutil,time
import torch
torch.set_num_threads(1)
B=Path('/opt/qawm-contact');N=B/'round11/fixed10-grasp-repaired-v2';T=B/'round11/matched-contact-campaign-v5-visual-reference'
Q=N/'QAT-fixed10-v44';Q.mkdir(exist_ok=False)
source=Q/'source';shutil.copytree(T/'QAT/source-v8-float-entry-binding',source)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
teacher=N/'exports/M0/H10/checkpoint.pt';payload=torch.load(teacher,map_location='cpu',weights_only=True)
export=json.loads((teacher.parent/'EXPORT.json').read_text());actual=payload['resume']['phase_updates']
assert actual==dict(grounding=0,H1=100,H5=100,H10=100)
assert sha(teacher)==export['checkpoint']['sha256']
data=json.loads((N/'DATA_READY.json').read_text());assert data['training_episode_count']==10
teacher_binding=dict(checkpoint_sha256=sha(teacher),architecture=payload['architecture'],
 model_source_manifest_sha256=payload['training_protocol']['model_source_manifest_sha256'],
 full_source_sha256=payload['training_protocol']['full_source_sha256'],
 phase_updates=actual,parent_campaign_manifest_hashes=payload['training_protocol']['campaign_manifest_hashes'],
 actual_optimizer_buffers={k:int(payload['state_dict'][k]) for k in ['optimizer_steps','world_optimizer_steps','perception_optimizer_steps']},
 initial_weights_only_transfer=payload['training_protocol']['initial_weights_only_transfer'],
 source_formal_flag=payload['training_protocol']['formal'],
 source_formal_flag_not_promoted=True,
 source_track='Completed registered small-data warm-start comparison; not from-scratch legacy formal campaign')
# Match original physical math, but allow multiple models in one QAT process.
backend=B/'round11/canonical-runtime-v44-multi-model';parent_backend=B/'round11/canonical-runtime-v23-synchronous-grasp'
shutil.copytree(parent_backend,backend)
p=backend/'synchronous_contact_integration_v21.py';s=p.read_text()
anchor='def install(physics):\n    owner=None;source=None'
assert s.count(anchor)==1
s=s.replace(anchor,"def install(physics):\n    for cls in type(physics).__mro__:\n        if cls.__dict__.get('_synchronous_contact_integration_v21',False):return dict(already_installed=True)\n    owner=None;source=None")
compile(s,str(p),'exec');p.write_text(s)
mf=json.loads((backend/'source-manifest.json').read_text());mf['files'][p.name]=sha(p);save(backend/'source-manifest.json',mf)
backend_amendment=dict(parent_path=str(parent_backend),parent_manifest_sha256=sha(parent_backend/'source-manifest.json'),
 revised_path=str(backend),revised_manifest_sha256=sha(backend/'source-manifest.json'),
 only_changed_file=p.name,change='Check already-installed class marker before inspecting dynamically replaced function source',
 valid_physical_math_or_NN_changed=False)
# Preserve strict old validation; add a distinct explicitly registered track.
p=source/'protocol.py';s=p.read_text();anchor='    if protocol.get(\'formal\') is not True or protocol.get(\'variant_id\',\'M0\')!=\'M0\':raise ValueError(\'Teacher must be the formal complete M0 model\')'
assert s.count(anchor)==1
replacement='''    matched=training_contract.get('matched_fixed10_teacher_binding')
    if matched:
        if protocol.get('variant_id')!='M0' or protocol.get('seed')!=seed:raise ValueError('Wrong registered fixed10 M0 teacher')
        if protocol.get('formal')!=matched['source_formal_flag']:raise ValueError('Teacher source scope was changed')
        if protocol.get('full_source_sha256')!=matched['full_source_sha256']:raise ValueError('Wrong actual float trainer')
        if payload.get('resume',{}).get('phase_updates')!=matched['phase_updates']:raise ValueError('Registered complete fixed10 budgets differ')
        if protocol.get('all_active_learned_modules_trainable') is not True:raise ValueError('Full trainable teacher required')
        for key,value in bindings.items():
            if protocol.get(key)!=value:raise ValueError('Teacher data/runtime binding mismatch:'+key)
        for key,value in matched['actual_optimizer_buffers'].items():
            if int(payload['state_dict'][key])!=value:raise ValueError('Actual pretrained/new-data optimizer counter mismatch:'+key)
        return dict(float_phase_updates=payload['resume']['phase_updates'],
            float_world_optimizer_steps=matched['actual_optimizer_buffers']['world_optimizer_steps'],
            float_grounding_optimizer_steps=matched['actual_optimizer_buffers']['perception_optimizer_steps'],
            track=matched['source_track'],inherited_pretraining_disclosed=True,original_formal_flag_preserved=True)
    if protocol.get('formal') is not True or protocol.get('variant_id','M0')!='M0':raise ValueError('Teacher must be the formal complete M0 model')'''
s=s.replace(anchor,replacement);compile(s,str(p),'exec');p.write_text(s)
p=source/'train_task_qat.py';s=p.read_text()
anchor="  for name,digest in campaign_hashes.items():\n   if payload['training_protocol']['campaign_manifest_hashes'].get(name)!=digest:raise ValueError('Teacher/QAT formal contract differs:'+name)"
assert s.count(anchor)==1
s=s.replace(anchor,"  if contract.get('matched_fixed10_teacher_binding'):\n   if payload['training_protocol']['campaign_manifest_hashes']!=contract['matched_fixed10_teacher_binding']['parent_campaign_manifest_hashes']:raise ValueError('Actual fixed10 parent campaign binding changed')\n  else:\n   for name,digest in campaign_hashes.items():\n    if payload['training_protocol']['campaign_manifest_hashes'].get(name)!=digest:raise ValueError('Teacher/QAT formal contract differs:'+name)")
s=s.replace('torch.set_num_threads(3);','torch.set_num_threads(1);')
# Remove obsolete hardcoded old-camera amendment text; declare actual operator.
lines=s.splitlines()
lines=[line for line in lines if not line.startswith("  protocol['visual_geometry_and_task_score_amendment']") and not line.startswith("  protocol['matched_contact_RGB_observer_amendment']")]
s='\n'.join(lines)+'\n'
anchor="  atomic_json(out/'protocol.json',protocol)"
assert s.count(anchor)>=1
s=s.replace(anchor,"  protocol['matched_fixed10_QAT_binding']=dict(teacher=contract['matched_fixed10_teacher_binding'],physical_backend=contract['matched_physical_backend_amendment'],observation='Same unmodified full-model causal observation operator as float joint training; only prediction-only task potential is installed',score_source_sha256=sha(Path(__file__).resolve().parent/'visual_task_potential_v1.py'),teacher_original_formal_flag_not_promoted=True)\n"+anchor,1)
compile(s,str(p),'exec');p.write_text(s)
# Full float training uses the model's native causal observer. Avoid installing
# the obsolete old-camera acceptance decorator on teacher or students.
(source/'matched_contact_observer_install.py').write_text('from visual_task_potential_v1 import install as task_potential\ndef install(model):\n    result=dict(native_full_model_observation_unchanged=True,task_score=task_potential(model))\n    model._matched_contact_observer=result\n    return result\n')
assert (source/'visual_task_potential_v1.py').exists()
campaign=Q/'campaign';shutil.copytree(T/'campaign',campaign)
contract=json.loads((campaign/'training_protocol.json').read_text())
contract['data']['training']=[e['episode'] for e in data['episodes']]
contract['observation_grounding']['optimizer_updates']=0
contract['float_joint']['effective_batch']=4
for row in contract['float_joint']['schedule']:row['motion_bearing_optimizer_updates']=100
contract.pop('perception_repair',None);contract.pop('reward_contract',None)
contract['from_scratch_native_initialization']=False
contract['matched_fixed10_teacher_binding']=teacher_binding
contract['matched_physical_backend_amendment']=backend_amendment
contract['QAT']['profiles']=['FP16','W8A8'];contract['QAT']['ordinary_and_contact_updates']=300
contract['QAT']['calibration_windows_per_H']=4
contract['QAT']['recipes']=['ordinary','contact']
contract['QAT']['explicit_scope']='Registered full fixed10 warm-start model; 300paired QAT commits per recipe with FP16/W8A8 on every commit; native physical arithmetic unchanged; fake quantization is not a true integer engine'
save(campaign/'training_protocol.json',contract)
save(Q/'EXACT_TEACHER_BINDING.json',teacher_binding);save(Q/'BACKEND_AMENDMENT.json',backend_amendment)
v=dict(schema='qawm-exact-fixed10-QAT-preparation-v44',epoch=time.time(),teacher=dict(path=str(teacher),sha256=sha(teacher)),
 source=str(source),campaign=str(campaign),backend=str(backend),teacher_training_source=str(N/'entry'),
 teacher_training_source_sha256=teacher_binding['full_source_sha256'],model_source=str(T/'source'),
 model_source_sha256=teacher_binding['model_source_manifest_sha256'],runtime=str(B/'round11/integrated-release-v7-margin2'),
 runtime_sha256=payload['training_protocol']['runtime_manifest_sha256'],framework_source=str(B/'source-v4-kernel5'),
 data=data['manifests'],target_optimizer_commits_per_recipe=300,recipes=['ordinary','contact'],profiles=['FP16','W8A8'],
 effective_batch=4,microbatch=4,calibration_windows_per_H=4,
 status='exact_teacher_and_fixed10_bindings_prepared; score_sync_and_CPU_preflight_required_before_GPU_queue',
 original_teacher_flags_or_weights_changed=False,formal_QAT_optimizer_updates=0)
save(Q/'PREPARED.json',v);print(json.dumps(v))
"""

if __name__=='__main__':
 compile(REMOTE,'prepare-fixed10-QAT-v44.py','exec')
 c=connection('10.103.9.37',50791)
 try:
  result=json.loads(execute(c,'env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /opt/qawm-contact/envs/train/bin/python -c '+shlex.quote(REMOTE),timeout=45))
  (HERE/'FIXED10_QAT_PREPARED_V44.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result))
 finally:c.close()
