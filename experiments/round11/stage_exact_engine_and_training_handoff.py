"""Admit unchanged normal graphs, queue independent checks, resume exact weights."""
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
DEST = B+'/round11/exact-native-and-stable-loss-v1'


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
            raise RuntimeError('Do not overwrite an existing maintenance attempt')
        files = {}
        for name in ['check_full_mppi_exact_projection.py', 'first_plan_executor_agreement.py', 'return_scale_mppi.py']:
            raw = (HERE/name).read_bytes()
            compile(raw, name, 'exec')
            put(s, DEST+'/source/'+name, raw)
            files['source/'+name] = hashlib.sha256(raw).hexdigest()
        old = B+'/round11/normal-projection-full-joint-v7'
        name = 'full_projection_joint_preflight_v5.py'
        files['source/'+name] = copy(s, s, old+'/source/'+name, DEST+'/source/'+name)
        files['BINDINGS.json'] = copy(s, s, old+'/BINDINGS.json', DEST+'/BINDINGS.json')
        name = 'queue_native_engine_and_stable_loss.py'
        raw = (HERE/name).read_bytes()
        put(s, DEST+'/'+name, raw)
        files[name] = hashlib.sha256(raw).hexdigest()
        put(s, DEST+'/SOURCE_MANIFEST.json', json.dumps(dict(files=files), indent=2).encode())
        # Check wrapper setup with CUDA disabled before borrowing a real GPU.
        for version in ['canonical-runtime-v17-exact-normal-graph', 'canonical-runtime-v18-stable-RGB-contact-likelihood']:
            args = [B+'/envs/train/bin/python', B+'/round11/'+version+'/run_canonical_backend.py',
                DEST+'/source/full_projection_joint_preflight_v5.py', '--model-source', T+'/source',
                '--runtime', B+'/round11/integrated-release-v7-margin2', '--output', DEST+'/entry-'+version,
                '--projection-variant', 'reference', '--check-entry']
            execute(c, "env CUDA_VISIBLE_DEVICES='' "+' '.join(shlex.quote(v) for v in args))
        old_owner = T+'/matched_experiment_owner_v11_inactive_certificate.py'
        source = s.open(old_owner).read().decode()
        source = source.replace('canonical-runtime-v16-inactive-cone-certificate', 'canonical-runtime-v17-exact-normal-graph')
        helper = '''def wait_owned_engine_maintenance(role,status):
    if role!='M0':return
    gate=ROOT/'operations/exact-normal-v17-native-and-loss-maintenance.json'
    while gate.exists():
        value=read(gate)
        if value.get('phase') in ('complete','failed'):return
        if time.time()>value.get('deadline_epoch',time.time()+1)+3600:raise RuntimeError('Owned engine maintenance exceeded deadline')
        save(status,dict(phase='waiting_owned_engine_and_loss_checks',variant=role,maintenance=value,epoch=time.time()))
        time.sleep(5)

def H10_phase_binding(status,role):
    path=ROOT/'phase-H10/READY.json'
    while not path.exists():
        save(status,dict(phase='awaiting_frozen_expanded_H10_data_and_matched_resume_contract',variant=role,epoch=time.time()))
        time.sleep(15)
    phase=read(path)
    if phase.get('schema')!='matched-H10-expanded-RGB-phase-v1':raise RuntimeError('Unexpected H10 phase schema')
    for key in ('training_entry','parent_binder'):
        value=phase[key]
        if sha(value['path'])!=value['sha256']:raise RuntimeError('Bound H10 code changed:'+key)
    release=BASE/'round11/canonical-runtime-v18-stable-RGB-contact-likelihood'
    while read(release/'ADMISSION.json').get('phase')!='qualified_for_training_continuation':
        save(status,dict(phase='awaiting_matched_H10_likelihood_joint_update_admission',variant=role,epoch=time.time()))
        time.sleep(15)
    return phase,release

'''
        source = source.replace('def train(role,ready,status):', helper+'def train(role,ready,status):', 1)
        anchor = "            command=[PYTHON,'-u',str(BASE/'round11/canonical-runtime-v17-exact-normal-graph/run_canonical_backend.py'),str(ROOT/'source/train_full_joint.py'),\n                     *args,'--phase',phase,'--horizon',str(h),'--burn-in','3','--output',str(out)]"
        assert source.count(anchor) == 1
        replacement = '''            wait_owned_engine_maintenance(role,status)
            entry=ROOT/'source/train_full_joint.py'
            release=BASE/'round11/canonical-runtime-v17-exact-normal-graph'
            phase_args=args.copy();parent_amendment=None
            if key=='H10':
                binding,release=H10_phase_binding(status,role)
                entry=Path(binding['training_entry']['path'])
                phase_ready=dict(ready,bindings=binding['bindings'])
                phase_args=common(phase_ready,gpu)+['--variant',role]
                phase_args[phase_args.index('--campaign')+1]=binding['campaign']
                if role=='A2':
                    p=BASE/'round6/formal-main-campaign-v1/ablation_variants.py'
                    phase_args+=['--variant-source',str(p),'--variant-sha',sha(p)]
                if not (out/'checkpoint.pt').exists():
                    binder=Path(binding['parent_binder']['path'])
                    subprocess.run([PYTHON,str(binder),'--role',role,'--phase-ready',str(ROOT/'phase-H10/READY.json'),'--parent',str(resume)],check=True)
                    parent_amendment=ROOT/'phase-H10/parents'/role/'RESUME_AMENDMENT.json'
            command=[PYTHON,'-u',str(release/'run_canonical_backend.py'),str(entry),
                     *phase_args,'--phase',phase,'--horizon',str(h),'--burn-in','3','--output',str(out)]
            if parent_amendment:command+=['--resume-amendment',str(parent_amendment)]'''
        source = source.replace(anchor, replacement, 1)
        anchor = "            before=old.get('phase_updates',{}).get(key,0)"
        assert source.count(anchor) == 1
        replacement = '''            before=old.get('phase_updates',{}).get(key,0)
            if (out/'checkpoint.pt').exists():
                import torch
                committed=torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=True)
                before=committed['resume']['phase_updates'][key]
                del committed'''
        source = source.replace(anchor, replacement, 1)
        owner_path = T+'/matched_experiment_owner_v13_exact_graph.py'
        compile(source, owner_path, 'exec')
        put(s, owner_path, source.encode())
        request = dict(phase='awaiting_owned_GPU0_checkpoint_release', deadline_epoch=time.time()+6*3600,
            root=DEST, neural_architecture_unchanged=True, future_H10_matched_phase_required=True)
        put(s, T+'/operations/exact-normal-v17-native-and-loss-maintenance.json', json.dumps(request, indent=2).encode())
        handoff = '''from pathlib import Path
import hashlib,json,os,signal,subprocess,time,shutil
B=Path(%r);T=Path(%r);D=Path(%r);new=%r
expected={'M0':str(T/'matched_experiment_owner_v12_projection_maintenance.py'),'A2':str(T/'matched_experiment_owner_v12_A2_projection_maintenance.py')}
def args(pid):
 p=Path('/proc',str(pid),'cmdline')
 return [x.decode() for x in p.read_bytes().split(b'\\0') if x] if p.exists() else []
owners={};workers={}
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  v=args(p.parent.name)
  for role in ['M0','A2']:
   if expected[role] in v and v[-1:]==[role]:owners[role]=int(p.parent.name)
   if str(T/'source/train_full_joint.py') in v and str(T/'runs'/role/'seed0/H5') in v:workers[role]=int(p.parent.name)
 except (OSError,UnicodeDecodeError):pass
if set(owners)!=set(expected) or set(workers)!=set(expected):raise RuntimeError('Require both verified owned supervisors and active full-model/ablation workers')
record=dict(phase='controlled_checkpoint_handoff_to_admitted_exact_backend',old_owners=owners,old_workers=workers,epoch=time.time(),neural_architecture_changed=False)
(D/'HANDOFF.json').write_text(json.dumps(record,indent=2))
for pid in owners.values():os.kill(pid,signal.SIGTERM)
for pid in workers.values():os.kill(pid,signal.SIGINT)
end=time.time()+80
while time.time()<end and any(str(T/'source/train_full_joint.py') in args(pid) for pid in workers.values()):time.sleep(1)
if any(str(T/'source/train_full_joint.py') in args(pid) for pid in workers.values()):raise RuntimeError('Owned graceful training stop pending')
for role,pid in workers.items():
 out=T/'runs'/role/'seed0/H5';permit=out/'CONTROLLED_RESUME.json'
 if permit.exists():shutil.copy2(permit,D/(role+'-previous-controlled-resume.json'))
 permit.write_text(json.dumps(dict(interrupted_worker_pid=pid,checkpoint_sha256=hashlib.sha256((out/'checkpoint.pt').read_bytes()).hexdigest(),reason='Admitted exact normal-graph execution; identical learned equations/data/optimizer/budget; preserve all committed updates',epoch=time.time()),indent=2))
queue=subprocess.Popen([str(B/'envs/train/bin/python'),'-u',str(D/'queue_native_engine_and_stable_loss.py')],stdout=(D/'queue.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
new_owners={}
for role in ['A2','M0']:
 child=subprocess.Popen([str(B/'envs/train/bin/python'),'-u',new,role],stdout=(T/'operations'/(role+'-owner-v13.log')).open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
 time.sleep(1)
 if child.poll() is not None:raise RuntimeError('Replacement '+role+' owner exited')
 new_owners[role]=child.pid
record.update(phase='v17_training_owners_live_GPU0_checks_then_M0_resume',new_owners=new_owners,queue_pid=queue.pid,epoch=time.time())
(D/'HANDOFF.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
''' % (B, T, DEST, owner_path)
        put(s, DEST+'/handoff.py', handoff.encode())
        result = execute(c, B+'/envs/train/bin/python '+shlex.quote(DEST+'/handoff.py'))
        print(result)
        (HERE/'EXACT_ENGINE_AND_TRAINING_HANDOFF.json').write_text(json.dumps(dict(
            root=DEST, handoff=json.loads(result), owner_sha256=hashlib.sha256(source.encode()).hexdigest(),
            source_files=files), indent=2), encoding='utf-8')
    finally:
        s.close()
        c.close()


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
