"""One bounded GPU pilot between existing transactions; always resume owner."""
from pathlib import Path
import json,os,signal,subprocess,time,traceback,hashlib
D=Path(__file__).resolve().parent
C=Path('/opt/qawm-contact/round11/continuation600-v175')
PY='/opt/qawm-contact/envs/train/bin/python'
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 p=Path(p);q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2));q.replace(p)
def identity(pid):
 p=Path('/proc')/str(pid)
 try:
  s=(p/'stat').read_text().rsplit(')',1)[1].split()
  return dict(start=s[19],state=s[0],cmd=(p/'cmdline').read_text().replace('\0',' '))
 except FileNotFoundError:return None
state=dict(pid=os.getpid(),actual_optimizer_updates=0)
def status(**v):state.update(v,epoch=time.time());write(D/'H10_OWNER_STATUS.json',state)
def interrupted(*_):raise TimeoutError('Bounded pilot owner deadline')
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGALRM,interrupted);signal.alarm(3400)
child=None;paused=None;watchdog=None
try:
 proof=read(D/'ADMISSION_SUPPORT.json')
 assert proof['full_model_gradient_all_finite'] and proof['forward_records']==9
 old=read(C/'OWNER_STATUS.json');owner=identity(old['pid']);worker=identity(old['worker_pid'])
 if not owner or str(C/'owner.py') not in owner['cmd'] or not worker:raise RuntimeError('Owner transaction changed')
 if old['variant']!='QAT' or old['phase']!='running_QAT':raise RuntimeError('Unexpected scheduling boundary; no pause issued')
 paused=(old['pid'],owner);os.kill(old['pid'],signal.SIGSTOP)
 # A separate watchdog survives an unexpected failure of this controller.
 watch='''import time,os,signal
from pathlib import Path
time.sleep(3500)
p=Path('/proc')/str(PID)
try:
 s=(p/'stat').read_text().rsplit(')',1)[1].split()
 if s[19]==START and s[0] in ('T','t'):os.kill(PID,signal.SIGCONT)
except FileNotFoundError:pass
'''.replace('PID',str(old['pid'])).replace('START',repr(owner['start']))
 watchdog=subprocess.Popen([PY,'-c',watch],start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 status(phase='waiting_current_training_checkpoint',owner_pid=old['pid'],worker_pid=old['worker_pid'],owner_identity=owner,worker_identity=worker)
 deadline=time.monotonic()+2500
 while time.monotonic()<deadline:
  current=identity(old['worker_pid'])
  if not current or current['state']=='Z':break
  if current['start']!=worker['start']:raise RuntimeError('Worker PID reused')
  time.sleep(10)
 else:raise TimeoutError('Current transaction did not end naturally')
 previous=read(Path(old['output'])/'status.json')
 if previous['phase'] not in ('complete','bounded_incomplete'):raise RuntimeError('Prior worker failed; resume its owner for repair')
 cfg=read(C/'PROTOCOL.json');parent=cfg['parents']['M0']['checkpoint']
 assert hashlib.sha256(Path(parent['path']).read_bytes()).hexdigest()==parent['sha256']
 out=D/'pilot-M0-H10-support'
 command=[PY,'-u',str(C/'launch.py'),'float',str(D/'train_full_joint_support.py'),
  '--model-source','/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference/source',
  '--model-source-sha','7bd396b268362556aa4ee292730128de95715b1e2e9a8f60cf77ca8e1cc56021',
  '--runtime','/opt/qawm-contact/round11/integrated-release-v7-margin2',
  '--runtime-sha','794f46c9485326fcd61e96a3075dbafc6ddafd028435dbef9316431001393624',
  '--seed','0','--device','cuda','--gpu','1','--phase','joint','--horizon','10','--burn-in','3','--variant','M0',
  '--output',str(out),'--max-seconds','600','--development-only','--development-updates','101','--development-batch','4','--resume',parent['path']]
 for name,binding in cfg['data']['manifests'].items():command+=['--'+name,binding['path'],'--'+name+'-sha',binding['sha256']]
 status(phase='running_full_model_training_pilot',command=command,parent=parent)
 with (D/'H10-pilot-training.log').open('ab') as f:
  child=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,
   env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
  status(pilot_pid=child.pid);code=child.wait(timeout=780)
 result=read(out/'status.json')
 status(phase='pilot_complete' if code==0 else 'pilot_failed',exit_code=code,result=result,
  actual_optimizer_updates=result.get('actual_optimizer_updates_this_block',0),formal_success_rate=None)
except BaseException as error:
 status(phase='requires_repair',error=repr(error),traceback=traceback.format_exc())
finally:
 if watchdog and watchdog.poll() is None:
  watchdog.terminate()
  try:watchdog.wait(timeout=5)
  except subprocess.TimeoutExpired:watchdog.kill();watchdog.wait()
 if child and child.poll() is None:
  os.killpg(child.pid,signal.SIGTERM)
  try:child.wait(timeout=20)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
 if paused:
  pid,original=paused;now=identity(pid)
  if now and now['start']==original['start']:os.kill(pid,signal.SIGCONT);status(original_training_owner_resumed=True)
