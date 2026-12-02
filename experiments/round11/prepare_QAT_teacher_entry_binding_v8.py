"""Fix the prospective formal QAT trainer/NN provenance-path mismatch."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
T='/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference'
D=T+'/QAT/source-v8-float-entry-binding'
c=connection('10.103.9.37',50791);s=c.open_sftp()
try:
 code='''from pathlib import Path
import shutil
T=Path(%r);D=Path(%r)
assert not (T/'QAT/seed0/calibration/status.json').exists() and not (T/'QAT/seed0/fit/status.json').exists()
assert not D.exists();shutil.copytree(T/'QAT/source-v7-matched-contact-budget-status',D);print('prepared')
'''%(T,D)
 execute(c,'python3 -c '+shlex.quote(code))
 s.put(str(HERE/'teacher_entry_binding.py'),D+'/teacher_entry_binding.py')
 code=r'''from pathlib import Path
import hashlib,json,sys,torch
T=Path(%r);D=Path(%r);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=D/'train_task_qat.py';text=p.read_text()
anchor=" p.add_argument('--stage',choices=('calibrate','fit'),required=True)"
assert text.count(anchor)==1;text=text.replace(anchor," p.add_argument('--teacher-training-source',required=True);p.add_argument('--teacher-training-source-sha',required=True)\n"+anchor,1)
old="  for name,digest in payload['training_protocol']['full_source_files'].items():\n   if sha(Path(a.model_source)/name)!=digest:raise ValueError('Teacher and QAT neural source differ:'+name)"
assert text.count(old)==1;text=text.replace(old,"  from teacher_entry_binding import verify_teacher_entry\n  teacher_entry=verify_teacher_entry(payload,a.teacher_training_source,a.teacher_training_source_sha)",1)
anchor="      architecture=ARCHITECTURE,model_source_manifest_sha256=a.model_source_sha,runtime_manifest_sha256=a.runtime_sha,"
assert text.count(anchor)==1;text=text.replace(anchor,anchor+"\n      teacher_training_entry=teacher_entry,teacher_training_source_sha256=a.teacher_training_source_sha,",1)
compile(text,str(p),'exec');p.write_text(text)
owner=(T/'qat_owner_v11_contact_budget_status.py').read_text()
owner=owner.replace('QAT/source-v7-matched-contact-budget-status/','QAT/source-v8-float-entry-binding/')
anchor="                         '--teacher',str(teacher),'--teacher-sha',sha(teacher),"
assert owner.count(anchor)==1
owner=owner.replace(anchor,anchor+"\n                         '--teacher-training-source',str(Path(phase['training_entry']['path']).parent),\n                         '--teacher-training-source-sha',phase['expected_new_protocol']['full_source_sha256'],",1)
owner_path=T/'qat_owner_v12_float_entry_binding.py';assert not owner_path.exists();compile(owner,str(owner_path),'exec');owner_path.write_text(owner)
# Inspect a real currently committed H10 teacher; do not alter its counters.
sys.path.insert(0,str(D))
from teacher_entry_binding import verify_teacher_entry
teacher=T/'runs/M0/seed0/H10/checkpoint.pt';before=sha(teacher);payload=torch.load(teacher,map_location='cpu',weights_only=True)
phase=json.loads((T/'phase-H10/READY.json').read_text());entry=Path(phase['training_entry']['path']).parent
proof=verify_teacher_entry(payload,entry,phase['expected_new_protocol']['full_source_sha256'])
try:verify_teacher_entry(payload,T/'source',phase['expected_new_protocol']['full_source_sha256'])
except ValueError:wrong_root_rejected=True
else:raise RuntimeError('Wrong neural-only root was admitted as the float trainer source')
from protocol import validate_formal_teacher
contract=json.loads((Path(phase['campaign'])/'training_protocol.json').read_text())
try:validate_formal_teacher(payload,contract,architecture=payload['architecture'],bindings={},seed=0)
except ValueError as e:
 assert 'budget incomplete' in str(e);incomplete_budget_rejected=True
else:raise RuntimeError('Incomplete actual teacher was promoted')
actual_counts=dict(payload['resume']['phase_updates']);unchanged_at_check=sha(teacher)==before
evidence=dict(phase='actual_H10_entry_binding_verified_and_incomplete_budget_refused',entry=proof,
 actual_teacher_counts=actual_counts,wrong_neural_source_root_rejected=wrong_root_rejected,
 incomplete_teacher_budget_rejected=incomplete_budget_rejected,checkpoint_sha256_read=before,
 checkpoint_still_same_at_postcheck=unchanged_at_check,checkpoint_writes_performed=0,GPU_jobs_started=0,formal_QAT_updates=0)
(D/'ACTUAL_ENTRY_BINDING_PROOF.json').write_text(json.dumps(evidence,indent=2))
manifest=dict(schema='qawm-prospective-QAT-actual-float-entry-binding-v8',
 files={p.name:sha(p) for p in D.iterdir() if p.is_file() and p.name!='source-manifest.json'},
 owner_source=dict(path=str(owner_path),sha256=sha(owner_path)),
 correction='Neural manifest stays separately verified; actual float trainer file table is verified at the explicitly bound H10 entry root',
 inherited_source_manifest_sha256=sha(T/'QAT/source-v7-matched-contact-budget-status/source-manifest.json'),
 actual_completed_M0_required=True,formal_QAT_optimizer_updates=0,GPU_jobs_started=0,active_owner_replaced=False)
(D/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+chr(10))
print(json.dumps(dict(root=str(D),manifest_sha256=sha(D/'source-manifest.json'),owner=manifest['owner_source'],proof=evidence)))
'''%(T,D)
 result=json.loads(execute(c,"env CUDA_VISIBLE_DEVICES='' /opt/qawm-contact/envs/train/bin/python -c "+shlex.quote(code),timeout=40))
 (HERE/'QAT_TEACHER_ENTRY_V8_PREPARED.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
finally:s.close();c.close()
