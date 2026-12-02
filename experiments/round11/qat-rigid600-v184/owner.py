"""Bounded, checkpoint-safe QAT queue interleaved with the owned float trainer."""
from pathlib import Path
import fcntl,json,os,signal,subprocess,time,traceback
from prepare import prepare,read,write,sha

D=Path(__file__).resolve().parent;F=D.parent/'rigid-position600-v182'
B=Path('/opt/qawm-contact');PY=str(B/'envs/train/bin/python')
child=None;paused=None;watchdog=None
state=dict(pid=os.getpid(),schema='qawm-repaired600-paired-QAT-owner-v184',gpu=1,formal_SR=None)
def save(**kw):state.update(kw,epoch=time.time());write(D/'OWNER_STATUS.json',state)
def process(pid):
    try:
        p=Path('/proc')/str(pid);s=(p/'stat').read_text().rsplit(')',1)[1].split()
        return dict(start=s[19],state=s[0],cmd=(p/'cmdline').read_text().replace('\0',' '))
    except FileNotFoundError:return None
def stop(*_):raise KeyboardInterrupt('Owned QAT queue stopped')
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGALRM,stop);signal.alarm(7*86400)
lock=(D/'owner.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)

def resume_float():
    global paused,watchdog
    if paused:
        pid,identity=paused;current=process(pid)
        if current and current['start']==identity['start']:os.kill(pid,signal.SIGCONT)
        paused=None
    if watchdog:
        watchdog.terminate();watchdog.wait(timeout=10);watchdog=None

def acquire_slot():
    global paused,watchdog
    status=read(F/'OWNER_STATUS.json');identity=process(status['pid'])
    if identity and identity['state']!='Z':
        if str(F/'owner.py') not in identity['cmd']:raise RuntimeError('Float supervisor identity differs')
        if identity['state']=='T':raise RuntimeError('Float supervisor is already paused by another owner')
        paused=(status['pid'],identity);os.kill(status['pid'],signal.SIGSTOP)
        current=process(status['pid'])
        if current and current['start']!=identity['start']:raise RuntimeError('Float supervisor PID recycled')
        own=process(os.getpid())
        code="""import time,os,signal
from pathlib import Path
def start(pid):
 try:return (Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[19]
 except FileNotFoundError:return None
for _ in range(25200):
 if start(MINE)!=MINE_START:
  if start(FLOAT)!=FLOAT_START:break
  os.kill(FLOAT,signal.SIGCONT);break
 time.sleep(10)
""".replace('MINE_START',repr(own['start'])).replace('MINE',str(os.getpid())).replace('FLOAT_START',repr(identity['start'])).replace('FLOAT',str(status['pid']))
        watchdog=subprocess.Popen([PY,'-c',code],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
        # Let an already running float transaction commit normally.
        deadline=time.monotonic()+2200
        while time.monotonic()<deadline:
            workers=[]
            for p in Path('/proc').iterdir():
                if not p.name.isdigit():continue
                v=process(p.name)
                if v and v['state']!='Z' and str(F/'launch.py') in v['cmd']:workers.append(p.name)
            if not workers:break
            save(phase='waiting_current_float_transaction',worker_pids=workers);time.sleep(15)
        else:raise TimeoutError('Float transaction did not complete before QAT slot')
    # Acquire the same lease to check idleness, then let the QAT entry own it.
    handle=(B/'leases/gpu1.lock').open('a+')
    try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:handle.close();raise RuntimeError('GPU1 lease remains occupied')
    uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    if any(row.split(',')[0].strip()==uuid for row in apps.splitlines()):
        handle.close();raise RuntimeError('GPU1 still has a process; no unrelated work will be stopped')
    handle.close()

def parent_death_signal():
    import ctypes
    ctypes.CDLL(None).prctl(1,signal.SIGTERM)

try:
    for name,digest in read(D/'SOURCE_FILES.json').items():
        if sha(D/name)!=digest:raise RuntimeError('Registered QAT queue source changed:'+name)
    while not (F/'FORMAL_QAT_READY.json').exists():
        v=read(F/'OWNER_STATUS.json')
        save(phase='waiting_repaired_M0_all600',float_phase=v.get('phase'),new_teacher_QAT_updates=0)
        time.sleep(20)
    prepared=prepare();save(phase='new_teacher_bound',teacher=prepared['teacher'])
    args=['--model-source',prepared['model_source'],'--model-source-sha',prepared['model_source_sha256'],
        '--framework-source',prepared['framework_source'],'--runtime',prepared['runtime'],'--runtime-sha',prepared['runtime_sha256'],
        '--teacher',prepared['teacher']['path'],'--teacher-sha',prepared['teacher']['sha256'],
        '--teacher-training-source',prepared['teacher_training_source'],'--teacher-training-source-sha',prepared['teacher_training_source_sha256'],
        '--campaign',prepared['campaign'],'--score-source',str(D/'source/planning_score.py'),'--score-sha',sha(D/'source/planning_score.py'),
        '--seed','0','--device','cuda','--gpu','1','--max-seconds','1200','--microbatch','4',
        '--recipes','ordinary,contact','--calibration-windows-per-H','4']
    for name,binding in prepared['data'].items():args+=['--'+name,binding['path'],'--'+name+'-sha',binding['sha256']]
    for stage,folder,resume_name in [('calibrate','calibration','calibration-resume.pt'),('fit','fit','paired-resume.pt')]:
        out=D/folder;out.mkdir(exist_ok=True)
        for block in range(1000):
            status=read(out/'status.json') if (out/'status.json').exists() else {}
            if status.get('complete'):break
            if status.get('phase') in ['failed','needs_data']:raise RuntimeError('QAT requires repair:'+str(status.get('error',status.get('last_rejection'))))
            command=[PY,'-u',str(D/'launch.py'),str(D/'source/train_task_qat.py'),*args,'--stage',stage,'--output',str(out)]
            if stage=='fit':command+=['--initialization',str(D/'calibration/calibrated-initialization.pt')]
            if (out/resume_name).exists():command+=['--resume',str(out/resume_name)]
            try:
                acquire_slot()
                with (out/('block-%04d.log'%block)).open('ab') as log:
                    child=subprocess.Popen(command,cwd=str(B),stdout=log,stderr=subprocess.STDOUT,preexec_fn=parent_death_signal,
                        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
                    started=time.monotonic()
                    while child.poll() is None:
                        status=read(out/'status.json') if (out/'status.json').exists() else {}
                        save(phase='calibrating' if stage=='calibrate' else 'paired_QAT_training',stage=stage,block=block,worker_pid=child.pid,actual_status=status)
                        if time.monotonic()-started>2100:raise TimeoutError('Bounded QAT block exceeded hard limit')
                        time.sleep(15)
                if child.returncode:raise RuntimeError('QAT block failed:'+str(out/('block-%04d.log'%block)))
                child=None
            finally:
                if child and child.poll() is None:
                    child.terminate()
                    try:child.wait(timeout=30)
                    except subprocess.TimeoutExpired:child.kill();child.wait()
                resume_float()
            status=read(out/'status.json')
            save(phase='yielding_to_matched_float_training',stage=stage,actual_status=status)
            time.sleep(60)
        else:raise RuntimeError('Bounded QAT block count exceeded')
    save(phase='paired_QAT600_complete',actual_status=read(D/'fit/status.json'),deployment_evaluation_still_required=True)
except BaseException as error:
    save(phase='requires_repair',error=repr(error),traceback=traceback.format_exc())
    raise
finally:
    if child and child.poll() is None:
        child.terminate()
        try:child.wait(timeout=30)
        except subprocess.TimeoutExpired:child.kill();child.wait()
    resume_float()
