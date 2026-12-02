"""Start the fixed contact-rich experiment after data and full AD gates pass."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import py_compile
import signal
import subprocess
import time

B=Path('/opt/qawm-contact');R=B/'round11'
OLD=R/'matched-contact-campaign-v3'
NEW=R/'matched-contact-campaign-v4-margin2'
PY=str(B/'envs/train/bin/python')
OLD_OWNER=str(R/'matched_experiment_owner.py')
STATUS=R/'CAMPAIGN4_HANDOFF_STATUS.json'
EXPECTED={str(s) for s in list(range(2026111401,2026111409))+list(range(2026111411,2026111415))}


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,value):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(value,indent=2));q.replace(p)


def selected_processes():
    selected=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args=[v.decode() for v in p.read_bytes().split(b'\0') if v]
            supervisor=OLD_OWNER in args and args[-1] in ('M0','A2','QAT')
            worker=str(OLD/'source/train_full_joint.py') in args or str(OLD/'QAT/source/train_task_qat.py') in args
            if supervisor or worker:
                selected.append(dict(pid=int(p.parent.name),argv=args,supervisor=supervisor))
        except (OSError,UnicodeDecodeError):pass
    return selected


def active(items):
    live=[]
    for item in items:
        p=Path('/proc',str(item['pid']),'cmdline')
        if p.exists() and p.read_bytes():
            if [v.decode() for v in p.read_bytes().split(b'\0') if v]!=item['argv']:
                raise RuntimeError('Owned PID was reused; refuse termination')
            live.append(item)
    return live


def handoff():
    if (NEW/'operations/HANDOFF_RECEIPT.json').exists():return
    ready=read(NEW/'READY.json')
    if set(ready['train_ids'])!=EXPECTED:raise RuntimeError('Frozen data cohort mismatch')
    bindings=read(NEW/'campaign/runtime-binding-v7.json')
    if sha(Path(bindings['path'])/'source-manifest.json')!=bindings['sha256']:
        raise RuntimeError('New runtime changed after freeze')
    gpu=read(R/'full-v7-GPU-check/status.json')
    if gpu['phase']!='complete' or not gpu['objective_accepted'] or len(gpu['gradient_groups'])!=18:
        raise RuntimeError('Full architecture numerical gate incomplete')
    for name,binding in ready['bindings'].items():
        if sha(Path(binding['path']))!=binding['sha256']:raise RuntimeError('Data binding changed:'+name)
    owner=NEW/'matched_experiment_owner.py';py_compile.compile(str(owner),doraise=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
    probe=subprocess.run([PY,str(NEW/'QAT/source/train_task_qat.py'),'--help'],env=env,capture_output=True,text=True,timeout=60)
    (NEW/'QAT/launch-import-preflight.log').write_text(probe.stdout+probe.stderr)
    if probe.returncode:raise RuntimeError('QAT source import preflight failed')
    selected=selected_processes()
    operations=NEW/'operations';operations.mkdir(exist_ok=True)
    receipt=dict(epoch=time.time(),scope='Fresh same-recipe contact-rich main and ablation run',
        old_running_dataset_not_modified=True,old_weights_and_counters_not_relabelled_as_new_results=True,
        architecture_changed=False,new_train_ids=sorted(EXPECTED),
        runtime_binding=bindings,old_processes=selected,
        old_statuses={role:read(OLD/f'operations/{role}-owner-status.json') for role in ['M0','A2','QAT']})
    save(operations/'HANDOFF_IN_PROGRESS.json',receipt)
    for item in sorted(selected,key=lambda x:not x['supervisor']):
        try:os.kill(item['pid'],signal.SIGTERM if item['supervisor'] else signal.SIGINT)
        except ProcessLookupError:pass
    deadline=time.time()+45
    while active(selected) and time.time()<deadline:time.sleep(.5)
    if active(selected):raise RuntimeError('Old owned process still alive; new training withheld')
    receipt['old_atomic_checkpoints']={}
    for role in ['M0','A2']:
        stage=OLD/f'runs/{role}/seed0/H1';checkpoint=stage/'checkpoint.pt'
        code='import torch,json,sys;p=torch.load(sys.argv[1],map_location="cpu",weights_only=False);print(json.dumps(p["resume"]["phase_updates"]))'
        counts=json.loads(subprocess.check_output([PY,'-c',code,str(checkpoint)],text=True))
        receipt['old_atomic_checkpoints'][role]=dict(path=str(checkpoint),sha256=sha(checkpoint),actual_phase_updates=counts,
            interrupted_status=read(stage/'status.json'))
    # Independent users may acquire a GPU meanwhile; wait, never terminate them.
    deadline=time.time()+8*3600
    while time.time()<deadline:
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
        if not apps.strip():break
        save(STATUS,dict(phase='awaiting_GPU_teardown_or_other_owner',epoch=time.time()));time.sleep(15)
    else:raise RuntimeError('Devices unavailable for8h; new training not launched')
    receipt['new_owners']={}
    for role in ['M0','A2','QAT']:
        with (operations/(role+'-owner.log')).open('a') as stream:
            proc=subprocess.Popen(['python3','-u',str(owner),role],stdin=subprocess.DEVNULL,
                                  stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        receipt['new_owners'][role]=proc.pid
    receipt.update(epoch=time.time(),actual_new_optimizer_updates_claimed=0)
    save(operations/'HANDOFF_RECEIPT.json',receipt)


if __name__=='__main__':
    with (R/'campaign4-handoff.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=time.time()+12*3600
        try:
            while not (NEW/'FREEZE_RECEIPT.json').exists():
                if time.time()>deadline:raise RuntimeError('Contact data freeze incomplete after12h')
                p=R/'MARGIN2_CAMPAIGN_FREEZE_STATUS.json';state=read(p) if p.exists() else {}
                if state.get('phase')=='failed':raise RuntimeError('Data freeze requires repair: '+str(state))
                save(STATUS,dict(phase='awaiting_frozen_contact_and_ungrasped_data',data_state=state,epoch=time.time()));time.sleep(30)
            handoff()
            save(STATUS,dict(phase='new_matched_owners_started',root=str(NEW),epoch=time.time()))
        except BaseException as error:
            save(STATUS,dict(phase='failed',error=repr(error),epoch=time.time()));raise
