"""Four nominal pilot episodes, one frozen checkpoint, original full endpoint."""
from pathlib import Path
import json,os,signal,subprocess,time,fcntl,math,traceback
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'fixed10-matched-evaluation-v3-measurement-tolerance'))
from evaluation_io_resilience_v2 import read_json,write_json
plan=read_json(D/'plan.json');seeds=plan['episode_seeds'];records=[];child=None
def save(phase,**kw):
    write_json(D/'PILOT_STATUS.json',dict(phase=phase,pid=os.getpid(),checkpoint=plan['checkpoint'],epoch=time.time(),**kw),essential=False)
def summarize():
    n=len(records);s=sum(r['success'] for r in records);ci=None
    if n:
        z=1.959963984540054;p=s/n;den=1+z*z/n;center=(p+z*z/(2*n))/den
        half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den;ci=[center-half,center+half]
    value=dict(scope='Frozen-checkpoint preliminary pilot; original300-control full-task endpoint',
        assigned_episodes=4,completed_episodes=n,successes=s,observed_SR=s/n if n else None,
        Wilson95CI=ci,all_four_complete=n==4,checkpoint=plan['checkpoint'],seeds=seeds,attempts=records,
        training_episodes=10,formal_final_test_SR=None,epoch=time.time())
    write_json(D/'PILOT_RESULTS.json',value,essential=True);return value
def stop(*_):raise KeyboardInterrupt('Owned fixed-four pilot stopped')
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGALRM,stop);signal.alarm(48*3600)
try:
    save('waiting_shared_GPU_after_current_episode');summarize()
    # The active developer episode keeps its lease. A waiting lock acquisition
    # requests the next available slot, without stopping or signaling its owner.
    with open(plan['native_queue_lock'],'a+') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        for seed in seeds:
            out=D/('seed'+str(seed));prior=read_json(out/'PILOT_ATTEMPT.json',required=False)
            if prior is not None:records.append(prior);summarize();continue
            if out.exists():raise RuntimeError('An unfinished pilot attempt is preserved; inspect before retrying')
            while True:
                try:
                    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=15)
                except subprocess.TimeoutExpired:
                    save('waiting_GPU_query',seed=seed);time.sleep(5);continue
                if not apps.strip():break
                save('waiting_prior_GPU_context_exit',seed=seed);time.sleep(5)
            command=[os.environ['QAWM_NATIVE_PYTHON'],'-u',str(Path(plan['package']['path'])/'run_diagnostic_native.py'),
                '--plan',str(D/'plan.json'),'--output',str(out),'--seed',str(seed),'--execute']
            started=time.time()
            with (D/('seed'+str(seed)+'.log')).open('ab') as log:
                child=subprocess.Popen(command,env=dict(os.environ,QAWM_DEVELOPMENT_LEASE_FD=str(lease.fileno())),
                    pass_fds=(lease.fileno(),),stdout=log,stderr=subprocess.STDOUT)
                while child.poll() is None:
                    current=read_json(out/'status.json',required=False)
                    save('frozen_checkpoint_pilot_running',seed=seed,worker_pid=child.pid,current=current,completed=len(records))
                    if time.time()-started>plan['per_trial_hard_timeout_s']:
                        child.send_signal(signal.SIGINT)
                        try:child.wait(timeout=30)
                        except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=30)
                        break
                    time.sleep(5)
            current=read_json(out/'status.json',required=False) or {}
            if current.get('phase')!='complete_diagnostic_attempt':
                write_json(D/'INFRASTRUCTURE_REPAIR_REQUIRED.json',dict(seed=seed,worker_exit=child.returncode,status=current,epoch=time.time()),essential=True)
                raise RuntimeError('Pilot infrastructure exception preserved; no task outcome assigned')
            result=dict(seed=seed,success=current.get('success') is True,outcome=current.get('outcome'),
                executed_controls=current.get('executed_controls'),started_epoch=started,ended_epoch=time.time(),
                worker_pid=child.pid,checkpoint=plan['checkpoint'])
            write_json(out/'PILOT_ATTEMPT.json',result,essential=True);records.append(result);summarize()
            save('pilot_episode_committed',seed=seed,completed=len(records))
    save('fixed_four_pilot_complete',results=summarize())
except BaseException as error:
    save('pilot_requires_attention',error=repr(error),traceback=traceback.format_exc());raise
finally:
    if child is not None and child.poll() is None:
        child.send_signal(signal.SIGINT)
        try:child.wait(timeout=30)
        except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=30)
