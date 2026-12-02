"""Correct only launcher-directory handling and retry a bounded GPU slot.

The failed immutable v5 attempt is retained. Current M0 training resumes from
its last atomically committed checkpoint; A2 is never signalled.
"""
import hashlib
import json
from pathlib import Path
import shlex
import sys
import time

from transfer_public_targets import connection, mkdir, read
from transfer_completed_native import copy, execute

HERE = Path(__file__).resolve().parent
B = '/opt/qawm-contact'
T = B+'/round11/matched-contact-campaign-v5-visual-reference'
DEST = B+'/round11/normal-projection-full-joint-v6'
OLD = B+'/round11/normal-projection-full-joint-v5'


def put(s, path, data):
    mkdir(s, str(Path(path).parent).replace('\\', '/'))
    with s.open(path, 'wb') as f:
        f.write(data)


def main():
    c = connection('10.103.9.37', 50791)
    s = c.open_sftp()
    try:
        try:
            s.stat(DEST)
        except IOError:
            pass
        else:
            raise RuntimeError('New version already exists; inspect instead of repeating the handoff')
        manifest = read(s, OLD+'/source-manifest.json')
        files = {}
        for name in manifest['files']:
            if name.startswith('../'):
                continue
            if name in ('full_projection_joint_preflight_v5.py', 'compare_projection_joint_v5.py'):
                raw = (HERE/name).read_bytes()
                compile(raw, name, 'exec')
                put(s, DEST+'/source/'+name, raw)
                files[name] = hashlib.sha256(raw).hexdigest()
            else:
                files[name] = copy(s, s, OLD+'/source/'+name, DEST+'/source/'+name)
        raw = (HERE/'queue_projection_gpu_v5.py').read_bytes()
        put(s, DEST+'/queue_projection_gpu_v5.py', raw)
        files['../queue_projection_gpu_v5.py'] = hashlib.sha256(raw).hexdigest()
        put(s, DEST+'/source-manifest.json', json.dumps(dict(files=files), indent=2).encode())
        copy(s, s, OLD+'/BINDINGS.json', DEST+'/BINDINGS.json')
        # Exercise the real immutable wrapper and its precreated stack-log
        # directory without touching CUDA or doing a model update.
        args = [B+'/envs/train/bin/python', B+'/round11/canonical-runtime-v16-inactive-cone-certificate/run_canonical_backend.py',
            DEST+'/source/full_projection_joint_preflight_v5.py', '--model-source', T+'/source',
            '--runtime', B+'/round11/integrated-release-v7-margin2', '--output', DEST+'/entry-check',
            '--projection-variant', 'reference', '--check-entry']
        execute(c, "env CUDA_VISIBLE_DEVICES='' "+' '.join(shlex.quote(v) for v in args))
        check = read(s, DEST+'/entry-check/status.json')
        if check.get('phase') != 'launcher_entry_verified' or check.get('GPU_jobs_started') != 0:
            raise RuntimeError('Real wrapper entry check failed')
        request = dict(phase='waiting_owned_M0_checkpoint_handoff', root=DEST,
            deadline_epoch=time.time()+6*3600, launcher_entry_check=check,
            neural_architecture_changed=False, original_training_resumes_on_v16=True)
        put(s, T+'/operations/normal-projection-v5-maintenance.json', json.dumps(request, indent=2).encode())
        code = '''from pathlib import Path
import hashlib,json,os,shutil,signal,subprocess,time
T=Path(%r);D=Path(%r);owner_path=str(T/'matched_experiment_owner_v12_projection_maintenance.py')
def argv(pid):
 p=Path('/proc',str(pid),'cmdline')
 return [x.decode() for x in p.read_bytes().split(b'\\0') if x] if p.exists() else []
owners=[];workers=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  v=argv(p.parent.name)
  if owner_path in v and v[-1:] == ['M0']:owners.append(int(p.parent.name))
  if str(T/'source/train_full_joint.py') in v and str(T/'runs/M0/seed0/H5') in v:workers.append(int(p.parent.name))
 except (OSError,UnicodeDecodeError):pass
if len(owners)!=1 or len(workers)!=1:raise RuntimeError('Require exactly one owned M0 owner/worker: '+str((owners,workers)))
before=json.loads((T/'runs/M0/seed0/H5/status.json').read_text())
record=dict(phase='stopping_owned_M0_for_repaired_bounded_probe',owner_pid=owners[0],worker_pid=workers[0],before=before,architecture_changed=False,epoch=time.time())
(D/'HANDOFF.json').write_text(json.dumps(record,indent=2))
os.kill(owners[0],signal.SIGTERM)
os.kill(workers[0],signal.SIGINT)
deadline=time.time()+90
while time.time()<deadline and str(T/'source/train_full_joint.py') in argv(workers[0]):time.sleep(1)
if str(T/'source/train_full_joint.py') in argv(workers[0]):raise RuntimeError('Owned M0 graceful stop pending; no new training launched')
checkpoint=T/'runs/M0/seed0/H5/checkpoint.pt';digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
permit=T/'runs/M0/seed0/H5/CONTROLLED_RESUME.json'
if permit.exists():shutil.copy2(permit,D/'PREVIOUS_CONTROLLED_RESUME.json')
permit.write_text(json.dumps(dict(interrupted_worker_pid=workers[0],checkpoint_sha256=digest,reason='Controlled retry of a launcher-only failure; original model/data/optimizer/recipe remain unchanged',epoch=time.time()),indent=2))
queue=subprocess.Popen([%r,'-u',str(D/'queue_projection_gpu_v5.py')],stdout=(D/'queue.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
owner=subprocess.Popen([%r,'-u',owner_path,'M0'],stdout=(T/'operations/M0-owner-v12-repaired-probe.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(1)
if owner.poll() is not None:raise RuntimeError('Owned resume supervisor exited; inspect exact log')
record.update(phase='repaired_probe_queued_M0_resume_owner_live',queue_pid=queue.pid,new_owner_pid=owner.pid,interrupted_worker_pid=workers[0],checkpoint_sha256=digest,after=json.loads((T/'runs/M0/seed0/H5/status.json').read_text()),epoch=time.time())
(D/'HANDOFF.json').write_text(json.dumps(record,indent=2));print(json.dumps({k:v for k,v in record.items() if k not in ('before','after')}))
''' % (T, DEST, B+'/envs/train/bin/python', B+'/envs/train/bin/python')
        put(s, DEST+'/handoff.py', code.encode())
        result = execute(c, B+'/envs/train/bin/python '+shlex.quote(DEST+'/handoff.py'))
        print(result)
        (HERE/'PROJECTION_V6_GPU_STAGE.json').write_text(json.dumps(dict(root=DEST,
            launcher_check=check, handoff=json.loads(result), source_files=files), indent=2), encoding='utf-8')
    finally:
        s.close()
        c.close()


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
