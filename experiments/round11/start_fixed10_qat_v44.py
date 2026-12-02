"""Freeze actual bindings, verify on CPU, and queue exclusive-GPU paired QAT."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
Q='/opt/qawm-contact/round11/fixed10-grasp-repaired-v2/QAT-fixed10-v44'
CODE=r'''
from pathlib import Path
import hashlib,importlib.util,json,os,subprocess,sys,time
import torch
torch.set_num_threads(1)
Q=Path(QPATH);prepared=json.loads((Q/'PREPARED.json').read_text());source=Q/'source'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
p=source/'train_task_qat.py';s=p.read_text()
anchor='a=p.parse_args();out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=bool(a.resume));started=time.monotonic();lease=None'
assert s.count(anchor)==1
s=s.replace(anchor,"a=p.parse_args();out=Path(a.output).resolve()\n if not a.resume and any((out/name).exists() for name in ['status.json','protocol.json','calibration-resume.pt','paired-resume.pt','calibrated-initialization.pt']):raise ValueError('QAT output already has scientific state; explicit resume required')\n out.mkdir(parents=True,exist_ok=True);started=time.monotonic();lease=None")
compile(s,str(p),'exec');p.write_text(s)
contract=json.loads((Path(prepared['campaign'])/'training_protocol.json').read_text())
qcontract=json.loads((source/'qat-contract.json').read_text());qcontract.update(schema='qawm-registered-fixed10-complete-model-QAT-v44',
 teacher=contract['matched_fixed10_teacher_binding'],data=dict(training=contract['data']['training'],RGB_weak_labels=True,nine_event_sidecar=True,
  same_scalar_rewards_as_actual_teacher=True,private_pose_or_contact_input=False),recipes=prepared['recipes'],
 target_task_optimizer_updates=300,effective_batch=4,actual_QAT_optimizer_updates_at_registration=0,
 physical_backend_amendment=contract['matched_physical_backend_amendment'],source_formal_scope_not_promoted=True)
save(source/'qat-contract.json',qcontract)
for p in source.glob('*.py'):compile(p.read_text(),str(p),'exec')
files={p.name:sha(p) for p in source.iterdir() if p.is_file() and p.suffix in ['.py','.json'] and p.name!='source-manifest.json'}
save(source/'source-manifest.json',dict(schema='qawm-fixed10-QAT-source-v44',files=files))
payload=torch.load(prepared['teacher']['path'],map_location='cpu',weights_only=True)
assert sha(prepared['teacher']['path'])==prepared['teacher']['sha256']==contract['matched_fixed10_teacher_binding']['checkpoint_sha256']
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
protocol=load('fixed10_qat_protocol_cpu_v44',source/'protocol.py')
for path,digest in [(prepared['model_source'],prepared['model_source_sha256']),(prepared['runtime'],prepared['runtime_sha256'])]:protocol.verified_source(path,digest)
bindings=dict(runtime_manifest_sha256=prepared['runtime_sha256'],dataset_manifest_sha256=prepared['data']['dataset']['sha256'],
 weak_image_label_manifest_sha256=prepared['data']['labels']['sha256'],quality_sha256=prepared['data']['quality']['sha256'],
 event_manifest_sha256=prepared['data']['events']['sha256'],reward_sidecar_manifest_sha256=None)
counts=protocol.validate_formal_teacher(payload,contract,architecture=payload['architecture'],bindings=bindings,seed=0)
entry=load('teacher_entry_cpu_v44',source/'teacher_entry_binding.py').verify_teacher_entry(payload,
 prepared['teacher_training_source'],prepared['teacher_training_source_sha256'])
for key,binding in prepared['data'].items():assert sha(binding['path'])==binding['sha256']
dataset=json.loads(Path(prepared['data']['dataset']['path']).read_text())
train_ids={str(e['episode_id']) for e in dataset['episodes'] if e['split']=='train'}
assert train_ids==set(contract['data']['training']) and len(train_ids)==10
amendment=contract['matched_physical_backend_amendment'];old=json.loads((Path(amendment['parent_path'])/'source-manifest.json').read_text())
new=json.loads((Path(prepared['backend'])/'source-manifest.json').read_text())
changed=[k for k in old['files'] if old['files'][k]!=new['files'].get(k)]
assert changed==['synchronous_contact_integration_v21.py']
for name,digest in new['files'].items():assert sha(Path(prepared['backend'])/name)==digest
m=load('multi_model_integrator_cpu_v44',Path(prepared['backend'])/'synchronous_contact_integration_v21.py')
AlreadyInstalled=type('AlreadyInstalled',(),{'_synchronous_contact_integration_v21':True})
assert m.install(AlreadyInstalled())==dict(already_installed=True)
proof=dict(schema='qawm-fixed10-QAT-CPU-preflight-v44',epoch=time.time(),teacher_and_data_bindings_valid=True,
 exact_teacher_sha256=prepared['teacher']['sha256'],actual_float_counters=counts,actual_float_training_entry=entry,
 training_ids=sorted(train_ids),multi_model_install_regression_passed=True,
 backend_modified_file_only=changed,QAT_source_manifest_sha256=sha(source/'source-manifest.json'),
 prediction_task_score_sha256=sha(source/'visual_task_potential_v1.py'),CUDA_used=False,
 actual_QAT_optimizer_updates=0,teacher_original_formal_flag_not_promoted=True,
 complete_neural_architecture_or_physical_math_changed=False,preflight_is_not_QAT_training_or_task_result=True)
save(Q/'CPU_PREFLIGHT.json',proof)
p=subprocess.Popen(['/opt/qawm-contact/envs/train/bin/python','-u',str(Q/'fixed10_qat_owner_v44.py')],
 env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),cwd='/opt/qawm-contact',
 stdout=(Q/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
record=dict(schema='qawm-registered-fixed10-QAT-queue-v44',pid=p.pid,epoch=time.time(),teacher=prepared['teacher'],
 phase='queued_for_first_exclusive_GPU_after_completed_ablation',CPU_preflight=proof,
 recipes=prepared['recipes'],profiles=prepared['profiles'],target_optimizer_commits_per_recipe=300,formal_QAT_updates=0)
save(Q/'QUEUE_START.json',record)
doc=Path('/opt/qawm-contact/source-v4-kernel5/Mini/doc');save(doc/'fixed10_QAT_queue_v44_20261103.json',record)
with (doc/'past_experiment.md').open('a') as f:f.write('\n\n### 2026-11-03 Exact full M0 fixed10 QAT V44\nBind checkpoint5333b263 with actual new-data counts0/100/100/100 and optimizer/perception/world counters5668/5048/620; preserve its original small-data formal=False scope and disclose warm-start lineage. Frozen10data, same actual scalar rewards, full NN and unchanged physical math. Paired ordinary/contact recipes, FP16/W8A8 every commit,300commits per recipe, effective batch4, train-only4calibration windows per H. Use float-native observation operator and shared V39terminal score; no stale camera decorators. Numerical backend changes only idempotent multi-model installation. CPU source/data/entry/counter preflight passed; queued behind A1/A3 under exclusive lease. Fake quantization is not an integer deployment engine. Actual QAT updates remain0 until measured.\n')
print(json.dumps(dict(pid=p.pid,phase=record['phase'],teacher=record['teacher'],source_manifest_sha256=proof['QAT_source_manifest_sha256'],CPU_preflight_passed=True,actual_QAT_optimizer_updates=0)))
'''
if __name__=='__main__':
 c=connection('10.103.9.37',50791);s=c.open_sftp()
 try:
  s.put(str(HERE/'visual_task_potential_release_v39.py'),Q+'/source/visual_task_potential_v1.py')
  s.put(str(HERE/'fixed10_qat_owner_v44.py'),Q+'/fixed10_qat_owner_v44.py')
  code=CODE.replace('QPATH',repr(Q));compile(code,'fixed10-QAT-CPU-queue-v44.py','exec')
  result=json.loads(execute(c,'env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /opt/qawm-contact/envs/train/bin/python -c '+shlex.quote(code),timeout=45))
  (HERE/'FIXED10_QAT_QUEUE_START_V44.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result))
 finally:s.close();c.close()
