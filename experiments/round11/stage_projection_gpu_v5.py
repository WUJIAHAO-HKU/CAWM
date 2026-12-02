"""Freeze the candidate and coordinate an owned, between-block GPU preflight."""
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
DEST = B+'/round11/normal-projection-full-joint-v5'
R = '/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'


def put(s, path, data):
    mkdir(s, str(Path(path).parent).replace('\\', '/'))
    with s.open(path, 'wb') as f:
        f.write(data)


def main():
    donor = connection('219.223.181.7', 25118)
    target = connection('10.103.9.37', 50791)
    s, d = donor.open_sftp(), target.open_sftp()
    try:
        try:
            d.stat(DEST)
        except IOError:
            pass
        else:
            raise RuntimeError('Versioned destination already exists; inspect instead of overwriting')
        ready = read(d, T+'/READY.json')
        origin = R+'/normal-projection-graph-candidate-v5/source'
        manifest = read(s, origin+'/SOURCE_MANIFEST.json')
        copied = {}
        for name, digest in manifest['files'].items():
            if Path(name).name != name:
                raise RuntimeError('Unexpected candidate member')
            actual = copy(s, d, origin+'/'+name, DEST+'/source/'+name)
            if actual != digest:
                raise RuntimeError('Candidate source changed: '+name)
            copied[name] = digest
        for name in ['full_projection_joint_preflight_v5.py', 'compare_projection_joint_v5.py']:
            raw = (HERE/name).read_bytes()
            compile(raw, name, 'exec')
            put(d, DEST+'/source/'+name, raw)
            copied[name] = hashlib.sha256(raw).hexdigest()
        raw = (HERE/'queue_projection_gpu_v5.py').read_bytes()
        compile(raw, 'queue_projection_gpu_v5.py', 'exec')
        put(d, DEST+'/queue_projection_gpu_v5.py', raw)
        copied['../queue_projection_gpu_v5.py'] = hashlib.sha256(raw).hexdigest()
        previous = B+'/round11/contact-H10-joint-update-preflight-v6-shared-jaw/inputs'
        old = read(d, previous+'/BINDINGS.json')
        bindings = dict(checkpoint=dict(path=previous+'/checkpoint.pt', sha256=old['checkpoint_sha256']),
            data=ready['bindings'], runtime_manifest_sha256=old['runtime_manifest_sha256'],
            development_only=True, source_manifest_sha256=ready['source_manifest_sha256'],
            TRAIN_keys=[['2026111401', 1], ['2026111402', 1], ['2026111402', 2], ['2026111404', 0]])
        put(d, DEST+'/BINDINGS.json', json.dumps(bindings, indent=2).encode())
        put(d, DEST+'/source-manifest.json', json.dumps(dict(files=copied), indent=2).encode())

        owner_old = T+'/matched_experiment_owner_v11_inactive_certificate.py'
        owner_new = T+'/matched_experiment_owner_v12_projection_maintenance.py'
        raw = d.open(owner_old).read()
        if hashlib.sha256(raw).hexdigest() != 'f376fd3216cbc2f8229aad7aadbd0e7027e86ace95c80fc30208cf7dae2abfaf':
            raise RuntimeError('Current owned orchestration differs from inspected v11')
        text = raw.decode()
        anchor = "            command=[PYTHON,'-u',str(BASE/'round11/canonical-runtime-v16-inactive-cone-certificate/run_canonical_backend.py'),str(ROOT/'source/train_full_joint.py'),"
        if text.count(anchor) != 1:
            raise RuntimeError('Ambiguous training launch anchor')
        helper = '''def wait_projection_maintenance(status):
    gate=ROOT/'operations/normal-projection-v5-maintenance.json'
    while gate.exists():
        value=read(gate)
        if value.get('phase') in ('complete','failed'):return
        if time.time()>value.get('deadline_epoch',time.time()+1)+3600:
            raise RuntimeError('Owned projection maintenance exceeded its declared deadline')
        save(status,dict(phase='waiting_owned_between_block_projection_preflight',variant='M0',maintenance=value,epoch=time.time()))
        time.sleep(5)

'''
        text = text.replace('def train(role,ready,status):', helper+'def train(role,ready,status):', 1)
        text = text.replace(anchor, "            if role=='M0':wait_projection_maintenance(status)\n"+anchor, 1)
        compile(text, owner_new, 'exec')
        put(d, owner_new, text.encode())
        request = dict(phase='waiting_owned_M0_block_release', deadline_epoch=time.time()+6*3600,
            root=DEST, inference_benchmark=False, formal=False, neural_architecture_changed=False,
            backend_promotion_automatic=False, current_worker_interrupted=False)
        put(d, T+'/operations/normal-projection-v5-maintenance.json', json.dumps(request, indent=2).encode())
        handoff = '''import json,os,signal,subprocess,time
from pathlib import Path
T=Path(%r);D=Path(%r);old=%r;new=%r
workers=[];owners=[]
for path in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  argv=[x.decode() for x in path.read_bytes().split(b'\\0') if x]
  if old in argv and argv[-1]=='M0':owners.append(int(path.parent.name))
  if str(T/'source/train_full_joint.py') in argv and 'M0' in argv:workers.append(int(path.parent.name))
 except (OSError,UnicodeDecodeError):pass
if len(owners)!=1 or len(workers)!=1:raise RuntimeError('Require one verified owned M0 supervisor and one active worker:'+str((owners,workers)))
queue=subprocess.Popen([%r,'-u',str(D/'queue_projection_gpu_v5.py')],stdout=(D/'queue.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
os.kill(owners[0],signal.SIGTERM)
for _ in range(40):
 if not Path('/proc',str(owners[0])).exists():break
 time.sleep(.1)
if not Path('/proc',str(workers[0])).exists():raise RuntimeError('Current training worker unexpectedly disappeared')
owner=subprocess.Popen([%r,'-u',new,'M0'],stdout=(T/'operations/M0-owner-v12.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(1)
if owner.poll() is not None:raise RuntimeError('Replacement owner exited; inspect exact log')
record=dict(phase='queue_and_maintenance_owner_live',old_owner_pid=owners[0],new_owner_pid=owner.pid,unchanged_training_worker_pid=workers[0],preflight_queue_pid=queue.pid,worker_interrupted=False,neural_architecture_changed=False,epoch=time.time())
(D/'HANDOFF.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
''' % (T, DEST, owner_old, owner_new, B+'/envs/train/bin/python', B+'/envs/train/bin/python')
        put(d, DEST+'/handoff.py', handoff.encode())
        result = execute(target, shlex.quote(B+'/envs/train/bin/python')+' '+shlex.quote(DEST+'/handoff.py'))
        print(result)
        (HERE/'PROJECTION_V5_GPU_STAGE.json').write_text(json.dumps(dict(root=DEST, source_files=copied,
            handoff=json.loads(result), epoch=time.time()), indent=2), encoding='utf-8')
    finally:
        s.close()
        d.close()
        donor.close()
        target.close()


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
