"""Replace only the idle QAT handoff with verified float-entry binding."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent;T='/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference'
c=connection('10.103.9.37',50791)
try:
 code=r'''from pathlib import Path
import hashlib,json,os,signal,subprocess,time
T=Path(%r);D=T/'QAT/source-v8-float-entry-binding';read=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
manifest=read(D/'source-manifest.json')
for name,digest in manifest['files'].items():assert sha(D/name)==digest,name
proof=read(D/'ACTUAL_ENTRY_BINDING_PROOF.json');assert proof['wrong_neural_source_root_rejected'] and proof['incomplete_teacher_budget_rejected']
new=Path(manifest['owner_source']['path']);assert sha(new)==manifest['owner_source']['sha256']
assert not (T/'QAT/seed0/calibration/status.json').exists() and not (T/'QAT/seed0/fit/status.json').exists()
old_status=read(T/'operations/QAT-owner-status.json');assert old_status['phase']=='awaiting_matched_full_M0'
old=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:args=[x.decode() for x in p.read_bytes().split(b'\0') if x]
 except (OSError,UnicodeDecodeError):continue
 if str(T/'qat_owner_v11_contact_budget_status.py') in args and args[-1]=='QAT':old.append(dict(pid=int(p.parent.name),args=args))
assert len(old)==1
(T/'operations/QAT-owner-v12-previous.json').write_text(json.dumps(dict(status=old_status,processes=old),indent=2))
os.kill(old[0]['pid'],signal.SIGTERM);deadline=time.time()+30
while time.time()<deadline:
 p=Path('/proc')/str(old[0]['pid'])/'cmdline'
 if not p.exists() or not p.read_bytes():break
 time.sleep(1)
else:raise RuntimeError('Old waiting QAT owner did not exit')
py='/opt/qawm-contact/envs/train/bin/python'
child=subprocess.Popen([py,'-u',str(new),'QAT'],stdout=(T/'operations/QAT-owner-v12.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(2)
if child.poll() is not None:
 rollback=subprocess.Popen([py,'-u',str(T/'qat_owner_v11_contact_budget_status.py'),'QAT'],stdout=(T/'operations/QAT-owner-v11-rollback.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
 raise RuntimeError('New waiting owner failed; former owner restored '+str(rollback.pid))
result=dict(phase='awaiting_actual_complete_M0_with_verified_trainer_entry',pid=child.pid,previous_owner=old,
 source=manifest['owner_source'],QAT_source_manifest_sha256=sha(D/'source-manifest.json'),
 formal_QAT_updates=0,actual_teacher_required=dict(grounding=5000,H1=100,H5=100,H10=100),
 full_architecture_and_effective_B4_unchanged=True,current_float_and_native_workers_interrupted=False,epoch=time.time())
(T/'operations/QAT-owner-v12-deployment.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
'''%T
 result=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=45));(HERE/'QAT_TEACHER_ENTRY_V12_ACTIVE.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
finally:c.close()
