"""Bind waiting formal QAT to the actual final H10 teacher and its data/backend."""
import hashlib
import json
from pathlib import Path
import shlex
import sys

from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
T='/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference'


def main():
    c=connection('10.103.9.37',50791)
    s=c.open_sftp()
    try:
        old=T+'/qat_owner_v5_inactive_certificate.py'
        source=s.open(old).read().decode()
        source=source.replace('canonical-runtime-v16-inactive-cone-certificate','canonical-runtime-v18-stable-RGB-contact-likelihood')
        anchor="    teacher_payload=torch.load(teacher,map_location='cpu',weights_only=True)"
        addition="""    phase_path=ROOT/'phase-H10/READY.json'
    if not phase_path.exists():raise RuntimeError('Completed teacher lacks its matched H10 data phase')
    phase=read(phase_path)
    if phase.get('schema')!='matched-H10-expanded-RGB-phase-v1':raise RuntimeError('Unexpected final teacher phase')
    ready=dict(ready,bindings=phase['bindings'])
    teacher_payload=torch.load(teacher,map_location='cpu',weights_only=True)
    if teacher_payload['resume']['phase_updates']!={'grounding':5000,'H1':100,'H5':100,'H10':100}:
        raise RuntimeError('QAT needs the full actual teacher budget')
    actual_protocol=teacher_payload['training_protocol']
    for key,value in phase['expected_new_protocol'].items():
        if actual_protocol.get(key)!=value:raise RuntimeError('QAT teacher differs from frozen H10 phase:'+key)
    for key,value in ready['bindings'].items():
        if sha(value['path'])!=value['sha256']:raise RuntimeError('QAT training data changed:'+key)
    if actual_protocol['model_source_manifest_sha256']!=ready['source_manifest_sha256']:
        raise RuntimeError('QAT neural source differs from the actual teacher')"""
        if source.count(anchor)!=1:
            raise ValueError('Unexpected QAT teacher loading block')
        source=source.replace(anchor,addition,1)
        anchor="    expected_backend=sha(release/'source-manifest.json')"
        addition="""    if read(release/'ADMISSION.json').get('phase')!='qualified_for_training_continuation':
        raise RuntimeError('Actual final teacher backend has not been qualified')
    expected_backend=sha(release/'source-manifest.json')"""
        assert source.count(anchor)==1
        source=source.replace(anchor,addition,1)
        anchor="    entry=ROOT/'QAT/source-v2-capture/train_task_qat.py'"
        replacement="""    args[args.index('--campaign')+1]=phase['campaign']
    entry=ROOT/'QAT/source-v2-capture/train_task_qat.py'
    save(ROOT/'operations/QAT-actual-teacher-binding.json',dict(teacher=str(teacher),teacher_sha256=sha(teacher),
        phase_ready_sha256=sha(phase_path),bindings=phase['bindings'],campaign=phase['campaign'],
        backend=str(release),backend_manifest_sha256=expected_backend,
        full_actual_updates=dict(grounding=5000,H1=100,H5=100,H10=100),epoch=time.time()))"""
        assert source.count(anchor)==1
        source=source.replace(anchor,replacement,1)
        new=T+'/qat_owner_v6_expanded_H10.py'
        compile(source,new,'exec')
        with s.open(new,'w') as stream:
            stream.write(source)
        code=r'''from pathlib import Path
import json,os,signal,subprocess,time
T=Path(%r);old=%r;new=%r
status=json.loads((T/'operations/QAT-owner-status.json').read_text())
if status.get('phase')!='awaiting_matched_full_M0' or status.get('formal_QAT_updates')!=0:
 raise RuntimeError('Only the inactive waiting QAT owner may be replaced')
owners=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  argv=[v.decode() for v in p.read_bytes().split(b'\0') if v]
  if old in argv and argv[-1:]==['QAT']:owners.append(int(p.parent.name))
  if any(v.endswith('train_task_qat.py') for v in argv):raise RuntimeError('An actual QAT worker is already active')
 except (OSError,UnicodeDecodeError):pass
if len(owners)!=1:raise RuntimeError('Expected exactly one owned waiting QAT supervisor')
for pid in owners:os.kill(pid,signal.SIGTERM)
deadline=time.time()+15
while any(Path('/proc',str(pid),'cmdline').exists() for pid in owners) and time.time()<deadline:time.sleep(.2)
child=subprocess.Popen(['/opt/qawm-contact/envs/train/bin/python','-u',new,'QAT'],stdout=(T/'operations/QAT-owner-v6.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(2)
if child.poll() is not None:raise RuntimeError('Updated QAT owner exited')
record=dict(phase='waiting_for_actual_completed_H10_teacher',old_owner=owners,new_owner=child.pid,
 actual_teacher_phase_binding_required=True,formal_QAT_updates=0,source_sha256=%r,epoch=time.time())
(T/'operations/QAT-owner-v6-deployment.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
''' % (T,old,new,hashlib.sha256(source.encode()).hexdigest())
        result=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
        (HERE/'QAT_EXPANDED_H10_OWNER_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result))
    finally:
        s.close();c.close()


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
