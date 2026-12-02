"""Borrow GPU0 after the current owned M0 block exits, then resume its owner.

SIGSTOP pauses only the scheduler. The active full training worker finishes
its existing bounded block without interruption. Finally always resumes the
verified scheduler; no live backend or formal update count is modified.
"""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import time

B=Path('/opt/qawm-contact');T=B/'round11/matched-contact-campaign-v5-visual-reference'
ROOT=Path(__file__).resolve().parent
PY=str(B/'envs/train/bin/python')
STATUS=ROOT/'OWNER.json'
state=dict(phase='preflight',pid=os.getpid(),formal_training_updates=0)
parent_pid=None;parent_command=None;parent_paused=False;child=None

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(**v):
    state.update(v,epoch=time.time());p=STATUS.with_suffix('.pending')
    p.write_text(json.dumps(state,indent=2));p.replace(STATUS)
def argv(pid):
    if not pid:return []
    try:return [v.decode() for v in Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0') if v]
    except (FileNotFoundError,ProcessLookupError,PermissionError):return []
def GPU0_apps():
    uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    return [row for row in rows.splitlines() if row.split(',')[0].strip()==uuid]
def interrupt(*_):raise KeyboardInterrupt('Bounded full-B4 adjoint qualification interrupted')
signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGALRM,interrupt);signal.alarm(6*3600)

try:
    manifest=read(ROOT/'SOURCE_MANIFEST.json')
    for name,digest in manifest['files'].items():
        if sha(ROOT/name)!=digest:raise RuntimeError('Qualification source changed:'+name)
    cpu=read(ROOT/'CPU_AD_PROOF.json')
    if cpu['phase']!='passed_complete_forward_and_selected_branch_VJP_checks' or cpu['source_sha256']!=sha(ROOT/'selected_normal_adjoint_candidate.py'):
        raise RuntimeError('Actual primitive AD proof is missing or mismatched')
    candidates=[]
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        args=argv(int(path.parent.name))
        if str(T/'matched_experiment_owner_v13_exact_graph.py') in args and args[-1:] == ['M0']:
            candidates.append((int(path.parent.name),args))
    if len(candidates)!=1:raise RuntimeError('Need the single verified owned M0 scheduler')
    parent_pid,parent_command=candidates[0]
    current=read(T/'runs/M0/seed0/H10/status.json');worker=current['pid'];worker_command=argv(worker)
    if current['phase_updates']['H10']>=100:save(phase='skipped_M0_completed_QAT_has_priority');raise SystemExit(0)
    if '--variant' not in worker_command or worker_command[worker_command.index('--variant')+1]!='M0':
        raise RuntimeError('Current worker does not match the owned M0 role')
    if not any(arg.endswith('/train_full_joint.py') for arg in worker_command):raise RuntimeError('Wrong training worker')
    receipt=dict(reason='Wait for the current full M0 block to exit, then validate a full B4/H10 backward optimization; current training worker remains uninterrupted',
        epoch=time.time(),scheduler_pid=parent_pid,scheduler_command=parent_command,
        continuing_training_worker_pid=worker,continuing_worker_command=worker_command,
        actual_updates_before=current['phase_updates'],source_sha256=sha(ROOT/'SOURCE_MANIFEST.json'))
    (ROOT/'SCHEDULER_PAUSE_RECEIPT.json').write_text(json.dumps(receipt,indent=2))
    os.kill(parent_pid,signal.SIGSTOP);parent_paused=True
    deadline=time.time()+3*3600
    while argv(worker)==worker_command and time.time()<deadline:
        live=read(T/'runs/M0/seed0/H10/status.json')
        save(phase='waiting_current_uninterrupted_M0_block',scheduler_pid=parent_pid,training_worker_pid=worker,
            actual_M0_phase_updates=live.get('phase_updates'),actual_worker_phase=live.get('phase'))
        time.sleep(20)
    if argv(worker)==worker_command:raise TimeoutError('Current owned block exceeded bounded wait; resume scheduler')
    finished=read(T/'runs/M0/seed0/H10/status.json')
    if finished.get('phase')=='failed':raise RuntimeError('Owned block failed independently; resume its owner for normal failure handling')
    if finished['phase_updates']['H10']>=100:
        save(phase='skipped_M0_completed_QAT_has_priority');raise SystemExit(0)
    with (B/'leases/gpu0.lock').open('a+') as lease:
        deadline=time.time()+900
        while time.time()<deadline:
            try:
                fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                if not GPU0_apps():break
                fcntl.flock(lease,fcntl.LOCK_UN)
            except BlockingIOError:pass
            save(phase='waiting_GPU0_actual_teardown');time.sleep(5)
        else:raise TimeoutError('GPU0 did not become exclusively available')
        for role in ['reference','candidate']:
            output=ROOT/role
            command=[PY,'-u',str(B/'round11/canonical-runtime-v18-stable-RGB-contact-likelihood/run_canonical_backend.py'),
                str(ROOT/'full_B4_validation.py'),'--model-source',str(T/'source'),
                '--runtime',str(B/'round11/integrated-release-v7-margin2'),
                '--output',str(output),'--projection-variant',role]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',QAWM_QA_LEASE_FD=str(lease.fileno()))
            child=subprocess.Popen(command,env=env,pass_fds=(lease.fileno(),),stdout=(ROOT/(role+'.log')).open('ab'),stderr=subprocess.STDOUT)
            save(phase='full_B4_H10_validation_running',variant=role,validation_worker_pid=child.pid,
                actual_formal_M0_updates_at_pause=finished['phase_updates'])
            rc=child.wait(timeout=3600)
            if rc:raise RuntimeError('Full B4 qualification worker failed; preserve actual evidence:'+role)
            deadline=time.time()+120
            while GPU0_apps() and time.time()<deadline:time.sleep(2)
            if GPU0_apps():raise RuntimeError('Prior QA CUDA process not torn down')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2')
        comparison=subprocess.run([PY,str(ROOT/'compare_selected_adjoint_full_B4.py')],env=env,
            stdout=(ROOT/'comparison.log').open('ab'),stderr=subprocess.STDOUT,timeout=120)
        save(phase='qualification_complete_training_backend_unchanged',comparison_returncode=comparison.returncode,
            admission=read(ROOT/'FULL_B4_ADMISSION.json'),formal_training_updates=0)
except BaseException as error:
    if not isinstance(error,SystemExit):save(phase='qualification_stopped',error=repr(error),formal_training_updates=0)
    raise
finally:
    if child is not None and child.poll() is None:
        child.terminate()
        try:child.wait(timeout=30)
        except subprocess.TimeoutExpired:child.kill();child.wait()
    if parent_paused and argv(parent_pid)==parent_command:
        os.kill(parent_pid,signal.SIGCONT)
        state.update(scheduler_resumed=True,resumed_scheduler_pid=parent_pid)
    else:state.update(scheduler_resumed=False,reason_if_not_resumed='Not paused or owned scheduler identity no longer matches')
    save()
