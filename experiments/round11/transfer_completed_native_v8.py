"""Transfer the actual expanded-H10 teacher, data lineage and physical helpers."""
from pathlib import Path
import hashlib
import json

HERE=Path(__file__).resolve().parent
base=HERE/'transfer_completed_native_v6.py'
source=base.read_text(encoding='utf-8')
source=source.replace('V6','V8').replace('-v6','-v8').replace('_v6','_v8')
anchor="            else:\n                expected=dict(grounding=5000,H1=100,H5=100,H10=100)"
replacement="""            else:
                owner=read(s,A+'/operations/M0-owner-status.json')
                if owner.get('phase')!='complete':
                    save(phase='awaiting_actual_completed_teacher_worker_exit',formal_SR=None)
                    time.sleep(15)
                    continue
                phase=read(s,A+'/phase-H10/READY.json')
                if phase.get('schema')!='matched-H10-expanded-RGB-phase-v1':raise RuntimeError('Unexpected final H10 binding')
                campaign=phase['campaign']
                backend='/opt/qawm-contact/round11/canonical-runtime-v18-stable-RGB-contact-likelihood'
                if read(s,backend+'/ADMISSION.json').get('phase')!='qualified_for_training_continuation':
                    raise RuntimeError('Completed teacher backend has not been admitted')
                metadata_code=\"import torch,json,hashlib;from pathlib import Path;p=Path(\"+repr(A+'/runs/M0/seed0/H10/checkpoint.pt')+\");x=torch.load(p,map_location='cpu',weights_only=True);print(json.dumps(dict(protocol=x['training_protocol'],phase_updates=x['resume']['phase_updates'],backend=x.get('training_backend_provenance',{}),contact=x.get('contact_recovery_provenance',{}),checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest())))\"
                metadata=json.loads(execute(a,'env CUDA_VISIBLE_DEVICES= /opt/qawm-contact/envs/train/bin/python -c '+shlex.quote(metadata_code)))
                if metadata['checkpoint_sha256']!=status['checkpoint_sha256']:raise RuntimeError('Completed checkpoint metadata differs')
                for key,value in phase['expected_new_protocol'].items():
                    if metadata['protocol'].get(key)!=value:raise RuntimeError('Completed teacher phase differs:'+key)
                expected_backend_sha=hashlib.sha256(s.open(backend+'/source-manifest.json').read()).hexdigest()
                if metadata['backend'].get('immutable_backend_manifest_sha256')!=expected_backend_sha:
                    raise RuntimeError('Final teacher actual numerical backend differs')
                expected=dict(grounding=5000,H1=100,H5=100,H10=100)"""
assert source.count(anchor)==1
source=source.replace(anchor,replacement,1)
source=source.replace("A+'/campaign/", "campaign+'/")
source=source.replace("ready=read(s,A+'/READY.json')", "ready=dict(read(s,A+'/READY.json'),bindings=phase['bindings'])")
anchor="                    qualification='Training budget completion; native development and independent evaluation are separate')"
replacement="""                    phase_ready=phase,actual_teacher_backend=metadata['backend'],
                    actual_teacher_contact_extensions=metadata['contact'],
                    qualification='Training budget completion; native development and independent evaluation are separate')"""
assert source.count(anchor)==1
source=source.replace(anchor,replacement,1)
anchor="helpers={'bind_completed_native_v8.py':'bind_completed_native_v8.py',"
assert source.count(anchor)==1
source=source.replace(anchor,anchor+"\n                    'bind_completed_native_v6.py':'bind_completed_native_v6.py',\n                    'NATIVE_EXACT_EXECUTOR_ADMISSION.json':'NATIVE_EXACT_EXECUTOR_ADMISSION.json',",1)
anchor="""                for left,right in helpers.items():
                    with (HERE/left).open('rb') as f,t.open(R+'/operations/'+right,'wb') as out:out.write(f.read())"""
replacement="""                contact_files=metadata['contact']['source_files']
                backend_files=read(s,backend+'/source-manifest.json')['files']
                for left,right in helpers.items():
                    if left in contact_files:
                        if contact_files[left]!=backend_files[left]:raise RuntimeError('Teacher helper source differs:'+left)
                        digest=copy(s,t,backend+'/'+left,R+'/operations/'+right)
                        if digest!=contact_files[left]:raise RuntimeError('Actual teacher helper changed in transfer:'+left)
                    else:
                        with (HERE/left).open('rb') as f,t.open(R+'/operations/'+right,'wb') as out:out.write(f.read())"""
assert source.count(anchor)==1
source=source.replace(anchor,replacement,1)
source=source.replace('watcher_source_sha256=SOURCE_SHA)',
    'watcher_source_sha256=SOURCE_SHA,base_watcher_sha256='+repr(hashlib.sha256(base.read_bytes()).hexdigest())+')',1)
compile(source,'<expanded-H10-actual-teacher-transfer>','exec')
exec(compile(source,'<expanded-H10-actual-teacher-transfer>','exec'))
