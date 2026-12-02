"""Version QAT's missing runtime training flag, verify, and restart at zero."""
from pathlib import Path
import json, shlex, sys
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
REMOTE=r"""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,time,py_compile
Q=Path('/opt/qawm-contact/round11/fixed10-grasp-repaired-v2/QAT-fixed10-v44')
PY=Path('/opt/qawm-contact/envs/train/bin/python')
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
active=read(Q/'ACTIVE_QAT_BINDING.json');old=Path(active['source']['path'])
assert sha(old/'source-manifest.json')==active['source']['sha256']
previous=read(Q/'OWNER_STATUS.json')
assert previous['phase']=='requires_repair'
for pid,token in [(previous.get('pid'),'fixed10_qat_owner_v49.py'),(580850,'train_task_qat.py')]:
 p=Path('/proc')/str(pid)/'cmdline'
 if p.exists() and token.encode() in p.read_bytes():raise RuntimeError('Previous owned QAT work is still live')
destination=Q/'source-chain-contract-v56'
if destination.exists():raise RuntimeError('Immutable V56 source already exists; inspect before retry')
shutil.copytree(old,destination,ignore=shutil.ignore_patterns('__pycache__'))
helper=destination/'matched_contact_observer_install.py'
s=helper.read_text();anchor='def install(model):\n';assert s.count(anchor)==1
s=s.replace(anchor,anchor+'''    # Float joint training explicitly initializes this runtime flag too.
    # Keep strict full-chain rejection; do not bypass chain_abort's contract.
    model.training_abort_on_invalid_chain=True
''')
s=s.replace('result=dict(native_full_model_observation_unchanged=True,','result=dict(strict_training_chain_abort_initialized=True,native_full_model_observation_unchanged=True,')
helper.write_text(s)
entry=destination/'train_task_qat.py';s=entry.read_text()
anchor="formal=True,actual_qat_optimizer_updates={}"
assert s.count(anchor)==1
s=s.replace(anchor,"formal=False,registered_fixed10_study=True,qualification_promoted=False,actual_qat_optimizer_updates={}")
entry.write_text(s)
for path in destination.glob('*.py'):py_compile.compile(str(path),doraise=True)
manifest=read(old/'source-manifest.json');manifest['files']={n:sha(destination/n) for n in manifest['files']}
manifest['runtime_chain_initialization_amendment']=dict(parent_manifest_sha256=active['source']['sha256'],
 change='Initialize the same strict runtime training-chain abort flag as float training for teacher and every student',
 model_weights_or_objectives_or_checks_or_budgets_changed=False)
(destination/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
prepared=read(active['active_prepared']['path']);prepared['source']=str(destination)
prepared['status']='Strict chain-abort flag initialized; exact teacher, losses, masks, and budgets unchanged'
prepared['chain_contract_amendment']=manifest['runtime_chain_initialization_amendment']
prepared_path=Q/'PREPARED_CHAIN_CONTRACT_V56.json';prepared_path.write_text(json.dumps(prepared,indent=2)+'\n')
diagnostic=Q/'diagnostics/qat_chain_contract_cpu_v56.py'
diagnostic.write_text(r'''from pathlib import Path
import hashlib,inspect,json,sys,time
import torch
torch.set_num_threads(1)
Q=Path(__file__).resolve().parents[1]
prepared=json.loads((Q/'PREPARED_CHAIN_CONTRACT_V56.json').read_text())
source=Path(prepared['source'])
sys.path[:0]=[str(source),prepared['model_source'],prepared['runtime'],prepared['framework_source']]
from full_model import restore_full_model,FullVisualQAWMContact
from matched_contact_observer_install import install
from training import chain_abort
from profiles import prepare_switchable,tensor_digest
assert not torch.cuda.is_initialized()
payload=torch.load(prepared['teacher']['path'],map_location='cpu',weights_only=True)
assert hashlib.sha256(Path(prepared['teacher']['path']).read_bytes()).hexdigest()==prepared['teacher']['sha256']
for binding in prepared['data'].values():
 assert hashlib.sha256(Path(binding['path']).read_bytes()).hexdigest()==binding['sha256']
text=inspect.getsource(FullVisualQAWMContact.imagine)
assert 'training_abort_on_invalid_chain' in text and 'InvalidPhysicalTrainingChain' in text
rows=[]
for role in ['teacher','student']:
 model=restore_full_model(payload,runtime_path=prepared['runtime'],runtime_sha256=prepared['runtime_sha256'],device='cpu',backend='tensor')
 if role=='student':prepare_switchable(model)
 before=tensor_digest(model.state_dict());parameters=sorted(id(p) for p in model.parameters())
 install(model)
 assert model.training_abort_on_invalid_chain is True
 with chain_abort(model,False):assert model.training_abort_on_invalid_chain is False
 assert model.training_abort_on_invalid_chain is True
 try:
  with chain_abort(model,False):raise ValueError('controlled context restoration check')
 except ValueError:pass
 assert model.training_abort_on_invalid_chain is True
 assert parameters==sorted(id(p) for p in model.parameters()) and before==tensor_digest(model.state_dict())
 rows.append(dict(role=role,logical_parameters=sum(p.numel() for p in model.parameters()),strict_flag=True,
  context_restoration_verified=True,all_state_tensors_unchanged=True))
 del model
failed=torch.load(Q/'calibration/calibration-resume.pt',map_location='cpu',weights_only=True)
assert failed['actual_qat_optimizer_updates']==0 and all(v==0 for v in failed['accepted'].values())
assert not failed['records']
proof=dict(schema='qawm-strict-chain-contract-CPU-v56',epoch=time.time(),teacher_and_data_bindings_valid=True,
 multi_model_install_regression_passed=True,models=rows,CUDA_started=False,actual_QAT_updates=0,
 QAT_source_manifest_sha256=hashlib.sha256((source/'source-manifest.json').read_bytes()).hexdigest(),
 previous_calibration_accepted=failed['accepted'],previous_calibration_updates=failed['actual_qat_optimizer_updates'],
 physical_rollout_or_success_not_claimed=True)
(Q/'CPU_PREFLIGHT_CHAIN_CONTRACT_V56.json').write_text(json.dumps(proof,indent=2)+'\n')
assert not torch.cuda.is_initialized()
print(json.dumps(proof))
''')
subprocess.run([str(PY),str(Path(prepared['backend'])/'run_canonical_backend.py'),str(diagnostic),
 '--model-source',prepared['model_source'],'--runtime',prepared['runtime'],
 '--output',str(Q/'diagnostics/canonical-chain-contract-v56')],
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),check=True,timeout=120,
 stdout=(Q/'diagnostics/chain-contract-v56.log').open('w'),stderr=subprocess.STDOUT)
proof=read(Q/'CPU_PREFLIGHT_CHAIN_CONTRACT_V56.json')
assert proof['teacher_and_data_bindings_valid'] and all(v==0 for v in proof['previous_calibration_accepted'].values())
# Preserve the failed zero-acceptance/zero-update attempt intact. No trained
# model or accepted calibration observation is discarded or relabelled.
archive=Q/'calibration-failed-missing-chain-flag-v49'
assert not archive.exists() and (Q/'calibration').resolve().parent==Q.resolve()
(Q/'calibration').rename(archive)
(Q/'OWNER_BEFORE_CHAIN_REPAIR_V56.json').write_text(json.dumps(previous,indent=2)+'\n')
owner=(Q/'fixed10_qat_owner_v49.py').read_text()
owner=owner.replace('PREPARED_SAFE_METADATA_V49.json','PREPARED_CHAIN_CONTRACT_V56.json').replace('CPU_PREFLIGHT_SAFE_METADATA_V49.json','CPU_PREFLIGHT_CHAIN_CONTRACT_V56.json')
owner=owner.replace("stage+'-block'+str(block)+'.log'","stage+'-v56-block'+str(block)+'.log'")
owner_path=Q/'fixed10_qat_owner_v56.py';owner_path.write_text(owner);py_compile.compile(str(owner_path),doraise=True)
new=dict(schema='qawm-QAT-strict-chain-runtime-amendment-v56',epoch=time.time(),
 active_prepared=dict(path=str(prepared_path),sha256=sha(prepared_path)),
 source=dict(path=str(destination),sha256=sha(destination/'source-manifest.json')),
 proof=dict(path=str(Q/'CPU_PREFLIGHT_CHAIN_CONTRACT_V56.json'),sha256=sha(Q/'CPU_PREFLIGHT_CHAIN_CONTRACT_V56.json')),
 actual_QAT_optimizer_updates=0,old_failed_attempt_preserved=str(archive),
 strict_chain_checks_retained=True,weights_or_training_budgets_unchanged=True)
temporary=Q/'ACTIVE_QAT_BINDING.pending';temporary.write_text(json.dumps(new,indent=2)+'\n');temporary.replace(Q/'ACTIVE_QAT_BINDING.json')
log=(Q/'owner-chain-contract-v56.log').open('ab')
proc=subprocess.Popen([str(PY),str(owner_path)],stdout=log,stderr=subprocess.STDOUT,cwd='/opt/qawm-contact',start_new_session=True)
log.close();new['pid']=proc.pid
(Q/'CHAIN_REPAIR_START_V56.json').write_text(json.dumps(new,indent=2)+'\n')
print(json.dumps(dict(amendment=new,proof=proof)))
"""


if __name__=='__main__':
    command=REMOTE
    if '--finish-prepared' in sys.argv:
        prefix=r'''
from pathlib import Path
import hashlib,json,os,subprocess,time,py_compile
Q=Path('/opt/qawm-contact/round11/fixed10-grasp-repaired-v2/QAT-fixed10-v44')
PY=Path('/opt/qawm-contact/envs/train/bin/python')
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
active=read(Q/'ACTIVE_QAT_BINDING.json');previous=read(Q/'OWNER_STATUS.json')
assert previous['phase']=='requires_repair' and 'v49' in active['source']['path']
prepared_path=Q/'PREPARED_CHAIN_CONTRACT_V56.json';prepared=read(prepared_path)
destination=Path(prepared['source']);diagnostic=Q/'diagnostics/qat_chain_contract_cpu_v56.py'
manifest=read(destination/'source-manifest.json')
assert manifest['runtime_chain_initialization_amendment']['parent_manifest_sha256']==active['source']['sha256']
for name,digest in manifest['files'].items():assert sha(destination/name)==digest
'''
        command=prefix+REMOTE[REMOTE.index('subprocess.run('):]
    client=connection('10.103.9.37',50791)
    try:result=json.loads(execute(client,'python3 -c '+shlex.quote(command),180))
    finally:client.close()
    (HERE/'QAT_CHAIN_REPAIR_START_V56.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))
