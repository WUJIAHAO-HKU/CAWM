"""Keep M0 running and retry the corrected generator after A2's current block."""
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
OLD = B+'/round11/normal-projection-full-joint-v6'
DEST = B+'/round11/normal-projection-full-joint-v7'


def put(s, path, raw):
    mkdir(s, str(Path(path).parent).replace('\\', '/'))
    with s.open(path, 'wb') as f:
        f.write(raw)


def main():
    c = connection('10.103.9.37', 50791)
    s = c.open_sftp()
    try:
        try:
            s.stat(DEST)
        except IOError:
            pass
        else:
            # Resume only the explicitly diagnosed, never-frozen input transfer.
            try:
                s.stat(DEST+'/REFERENCE_TRANSFER_RECOVERY.json')
            except IOError:
                raise RuntimeError('Inspect the existing v7 rather than restaging it')
            for marker in ['SOURCE_MANIFEST.json', 'HANDOFF.json', 'QUEUE_STATUS.json']:
                try:
                    s.stat(DEST+'/'+marker)
                except IOError:
                    continue
                raise RuntimeError('Never rewrite a frozen or launched v7 package')
        source = read(s, OLD+'/source-manifest.json')
        files = {}
        for name in source['files']:
            if name.startswith('../'):
                continue
            if name == 'normal_projection_graph_candidate.py':
                raw = (HERE/name).read_bytes()
                compile(raw, name, 'exec')
                put(s, DEST+'/source/'+name, raw)
                digest = hashlib.sha256(raw).hexdigest()
            else:
                digest = copy(s, s, OLD+'/source/'+name, DEST+'/source/'+name)
            files['source/'+name] = digest
        for name in ['check_projection_codegen_context.py']:
            raw = (HERE/name).read_bytes()
            put(s, DEST+'/source/'+name, raw)
            files['source/'+name] = hashlib.sha256(raw).hexdigest()
        name = 'queue_projection_gpu_v7.py'
        raw = (HERE/name).read_bytes()
        put(s, DEST+'/'+name, raw)
        files[name] = hashlib.sha256(raw).hexdigest()
        files['BINDINGS.json'] = copy(s, s, OLD+'/BINDINGS.json', DEST+'/BINDINGS.json')
        status = read(s, OLD+'/reference/status.json')
        if status.get('phase') != 'complete' or status.get('actual_optimizer_updates') != 1:
            raise RuntimeError('A complete full-model reference update is required')
        reference = {}
        for name in ['status.json', 'numerical-evidence.pt']:
            path = 'reference/'+name
            # Same-host immutable evidence should not be pipelined through
            # one SFTP channel in both directions: its windows can deadlock.
            code = "from pathlib import Path;import hashlib,os;src=Path("+repr(OLD+'/'+path)+");dst=Path("+repr(DEST+'/'+path)+");dst.parent.mkdir(parents=True,exist_ok=True);os.link(src,dst) if not dst.exists() else None;h=hashlib.sha256(src.read_bytes()).hexdigest();assert hashlib.sha256(dst.read_bytes()).hexdigest()==h;print(h)"
            reference[path] = execute(c, 'python3 -c '+shlex.quote(code)).strip()
        provenance = dict(original_root=OLD, original_reference_status=status,
            copied_reference_files=reference, source_bindings_sha256=files['BINDINGS.json'],
            model_data_runtime_optimizer_seed_and_selected_windows_identical=True,
            reference_gpu_index=0, candidate_gpu_index=1,
            GPUs='Two A100-SXM4-80GB on the same host', inference_benchmark=False)
        raw = json.dumps(provenance, indent=2).encode()
        put(s, DEST+'/REFERENCE_BINDING.json', raw)
        files['REFERENCE_BINDING.json'] = hashlib.sha256(raw).hexdigest()
        put(s, DEST+'/SOURCE_MANIFEST.json', json.dumps(dict(files=files), indent=2).encode())
        message = execute(c, "env CUDA_VISIBLE_DEVICES='' /opt/qawm-contact/envs/train/bin/python "+shlex.quote(DEST+'/source/check_projection_codegen_context.py'))
        check = read(s, DEST+'/source/CODEGEN_CONTEXT_CHECK.json')
        if check.get('phase') != 'all_codegen_context_guards_passed':
            raise RuntimeError('Raw/history FP32/FP64 source guards not verified')
        print(message)
        original = T+'/matched_experiment_owner_v11_inactive_certificate.py'
        new_owner = T+'/matched_experiment_owner_v12_A2_projection_maintenance.py'
        raw = s.open(original).read()
        if hashlib.sha256(raw).hexdigest() != 'f376fd3216cbc2f8229aad7aadbd0e7027e86ace95c80fc30208cf7dae2abfaf':
            raise RuntimeError('Inspected A2 orchestration changed')
        text = raw.decode()
        helper = '''def wait_A2_projection_maintenance(status):
    gate=ROOT/'operations/normal-projection-v7-maintenance.json'
    while gate.exists():
        value=read(gate)
        if value.get('phase') in ('complete','failed'):return
        if time.time()>value.get('deadline_epoch',time.time()+1)+3600:
            raise RuntimeError('Owned A2 projection maintenance exceeded its deadline')
        save(status,dict(phase='waiting_owned_between_block_projection_preflight',variant='A2',maintenance=value,epoch=time.time()))
        time.sleep(5)

'''
        anchor = "            command=[PYTHON,'-u',str(BASE/'round11/canonical-runtime-v16-inactive-cone-certificate/run_canonical_backend.py'),str(ROOT/'source/train_full_joint.py'),"
        if text.count(anchor) != 1:
            raise RuntimeError('Ambiguous A2 launch anchor')
        text = text.replace('def train(role,ready,status):', helper+'def train(role,ready,status):', 1)
        text = text.replace(anchor, "            if role=='A2':wait_A2_projection_maintenance(status)\n"+anchor, 1)
        compile(text, new_owner, 'exec')
        put(s, new_owner, text.encode())
        gate = dict(phase='waiting_owned_A2_block_release', root=DEST, deadline_epoch=time.time()+6*3600,
                    M0_worker_interrupted=False, codegen_entry_check=check)
        put(s, T+'/operations/normal-projection-v7-maintenance.json', json.dumps(gate, indent=2).encode())
        handoff = '''from pathlib import Path
import json,os,signal,subprocess,time
T=Path(%r);D=Path(%r);old=%r;new=%r
owners=[];workers=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  v=[x.decode() for x in p.read_bytes().split(b'\\0') if x]
  if old in v and v[-1:]==['A2']:owners.append(int(p.parent.name))
  if str(T/'source/train_full_joint.py') in v and str(T/'runs/A2/seed0/H5') in v:workers.append(int(p.parent.name))
 except (OSError,UnicodeDecodeError):pass
if len(owners)!=1 or len(workers)!=1:raise RuntimeError('Require the verified A2 owner and current worker:'+str((owners,workers)))
queue=subprocess.Popen([%r,'-u',str(D/'queue_projection_gpu_v7.py')],stdout=(D/'queue.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
os.kill(owners[0],signal.SIGTERM)
for _ in range(40):
 if not Path('/proc',str(owners[0])).exists():break
 time.sleep(.1)
if not Path('/proc',str(workers[0])).exists():raise RuntimeError('A2 worker disappeared unexpectedly')
owner=subprocess.Popen([%r,'-u',new,'A2'],stdout=(T/'operations/A2-owner-v12.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(1)
if owner.poll() is not None:raise RuntimeError('New A2 supervisor failed')
record=dict(phase='candidate_requeued_after_A2_current_block',old_owner_pid=owners[0],new_owner_pid=owner.pid,unchanged_A2_worker_pid=workers[0],queue_pid=queue.pid,M0_worker_interrupted=False,A2_worker_interrupted=False,epoch=time.time())
(D/'HANDOFF.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
''' % (T, DEST, original, new_owner, B+'/envs/train/bin/python', B+'/envs/train/bin/python')
        put(s, DEST+'/handoff.py', handoff.encode())
        result = execute(c, B+'/envs/train/bin/python '+shlex.quote(DEST+'/handoff.py'))
        print(result)
        (HERE/'PROJECTION_V7_GPU_STAGE.json').write_text(json.dumps(dict(root=DEST,
            codegen_check=check, handoff=json.loads(result), source_files=files), indent=2), encoding='utf-8')
    finally:
        s.close()
        c.close()


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
