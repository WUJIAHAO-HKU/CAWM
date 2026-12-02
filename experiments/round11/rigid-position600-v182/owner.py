"""Matched repaired-physics continuation; preserve immutable earlier branches."""
from pathlib import Path
import hashlib,json,os,signal,subprocess,time,traceback,shutil,fcntl
D=Path(__file__).resolve().parent;B=Path('/opt/qawm-contact')
OLD=B/'round11/continuation600-v175';N=B/'round11/fixed10-grasp-repaired-v2'
PY=str(B/'envs/train/bin/python')
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
 p=Path(p);q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2));q.replace(p)
def process(pid):
 p=Path('/proc')/str(pid)
 try:
  s=(p/'stat').read_text().rsplit(')',1)[1].split()
  return dict(start=s[19],state=s[0],cmd=(p/'cmdline').read_text().replace('\0',' '))
 except FileNotFoundError:return None
state=dict(pid=os.getpid(),schema='qawm-matched-rigid-position-training-owner-v182',gpu=1)
def save(**v):state.update(v,epoch=time.time());write(D/'OWNER_STATUS.json',state)
def stop(*_):raise KeyboardInterrupt('Owned training supervisor stopped')
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGALRM,stop);signal.alarm(7*86400)
lock=(D/'owner.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
child=None;paused=None;watchdog=None
try:
 cfg=read(D/'PROTOCOL.json')
 for name,digest in read(D/'SOURCE_FILES.json').items():
  if sha(D/name)!=digest:raise RuntimeError('Frozen continuation source changed:'+name)
 import torch
 torch.set_num_threads(1)
 def latest(v):
  paths=[Path(cfg['parents'][v]['checkpoint']['path'])]+list((D/'runs'/v).glob('H*/checkpoint.pt'))
  items=[]
  for p in paths:
   x=torch.load(p,map_location='cpu',weights_only=True)
   items.append((sum(x['resume']['phase_updates'].values()),p.stat().st_mtime,p,x['resume']['phase_updates']))
  return max(items,key=lambda x:(x[0],x[1]))
 if not (D/'HANDOFF_COMPLETE.json').exists():
  old=read(OLD/'OWNER_STATUS.json');identity=process(old['pid']);worker=process(old['worker_pid'])
  if not identity or str(OLD/'owner.py') not in identity['cmd'] or not worker:raise RuntimeError('Original transaction is unavailable')
  paused=(old['pid'],identity);os.kill(old['pid'],signal.SIGSTOP)
  own=process(os.getpid())
  code="""import time,os,signal
from pathlib import Path
def start(pid):
 try:return (Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[19]
 except FileNotFoundError:return None
for _ in range(7*24*180):
 if start(CONTROLLER)!=CONTROLLER_START:
  if start(OWNER)==OWNER_START:os.kill(OWNER,signal.SIGCONT)
  break
 time.sleep(20)
""".replace('CONTROLLER_START',repr(own['start'])).replace('CONTROLLER',str(os.getpid())).replace('OWNER_START',repr(identity['start'])).replace('OWNER',str(old['pid']))
  watchdog=subprocess.Popen([PY,'-c',code],start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  write(D/'HANDOFF_START.json',dict(epoch=time.time(),owner_pid=old['pid'],owner_identity=identity,worker_pid=old['worker_pid'],worker_identity=worker,old_status=old))
  deadline=time.monotonic()+3200
  while time.monotonic()<deadline:
   current=process(old['worker_pid'])
   if not current or current['state']=='Z':break
   if current['start']!=worker['start']:raise RuntimeError('Original worker identity changed')
   save(phase='waiting_original_transaction_checkpoint',old_worker_pid=old['worker_pid']);time.sleep(15)
  else:raise TimeoutError('Original bounded transaction did not finish')
  old_result=read(Path(old['output'])/'status.json')
  if old_result['phase'] not in ['complete','bounded_incomplete']:raise RuntimeError('Original worker did not finish cleanly')
  save(phase='starting_matched_repaired_continuation',old_transaction=old_result['phase'])
  # Keep the former supervisor recoverable until a real new update is saved.
 def retire_previous():
  global paused,watchdog
  if paused:
   pid,identity=paused;p=process(pid)
   if p and p['start']==identity['start']:
    write(OLD/'RETIRED_BY_V182.json',dict(epoch=time.time(),replacement=str(D/'owner.py'),reason='Complete H10 GPU update validates uniform rotational/all-support solver repair; preserve prior branch'))
    os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
    deadline=time.monotonic()+15
    while process(pid) and process(pid)['state']!='Z' and time.monotonic()<deadline:time.sleep(.2)
    if process(pid) and process(pid)['state']!='Z':raise RuntimeError('Former supervisor did not retire')
   paused=None
  if watchdog:watchdog.terminate();watchdog.wait(timeout=10);watchdog=None
  write(D/'HANDOFF_COMPLETE.json',dict(epoch=time.time(),old_branch_preserved=str(OLD),new_training_committed=True))
 def run(v,h,checkpoint):
  global child
  out=D/'runs'/v/('H'+str(h));out.mkdir(parents=True,exist_ok=True)
  entry=N/('entry-finite-gradient-v40' if v=='A3' else 'entry')/'train_full_joint.py'
  command=[PY,'-u',str(D/'launch.py'),'float',str(entry),
   '--model-source',cfg['model_source']['path'],'--model-source-sha',cfg['model_source']['sha256'],
   '--runtime',cfg['runtime']['path'],'--runtime-sha',cfg['runtime']['sha256'],
   '--seed','0','--device','cuda','--gpu','1','--phase','joint','--horizon',str(h),'--burn-in','3',
   '--variant',v,'--output',str(out),'--max-seconds','1200','--development-only',
   '--development-updates','200','--development-batch','4','--resume',str(checkpoint)]
  if v!='M0':command+=['--variant-source',str(N/'ablation_variants.py'),'--variant-sha',sha(N/'ablation_variants.py')]
  for name,binding in cfg['data']['manifests'].items():command+=['--'+name,binding['path'],'--'+name+'-sha',binding['sha256']]
  save(phase='running_float',variant=v,H=h,command=command,output=str(out))
  with (out/'worker.log').open('ab') as log:
   child=subprocess.Popen(command,cwd=str(B),stdout=log,stderr=subprocess.STDOUT,
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
   started=time.monotonic()
   while child.poll() is None:
    current=read(out/'status.json') if (out/'status.json').exists() else {}
    save(worker_pid=child.pid,actual_status={k:current.get(k) for k in ['phase','phase_updates','actual_optimizer_updates_this_block','elapsed_s','error']})
    if time.monotonic()-started>2100:raise TimeoutError('Bounded worker exceeded hard limit')
    time.sleep(15)
  if child.returncode:raise RuntimeError('Worker failed: '+str(out/'worker.log'))
  child=None;result=read(out/'status.json')
  if paused and result.get('actual_optimizer_updates_this_block',0)>0:retire_previous()
  return result
 for cycle in range(1000):
  counts={v:latest(v)[3] for v in cfg['variants']};save(cycle=cycle,float_counts=counts)
  for v in cfg['variants']:
   _,_,cp,counts_v=latest(v);todo=[h for h in [1,5,10] if counts_v['H'+str(h)]<200]
   if not todo:continue
   h=todo[0];result=run(v,h,cp)
   _,_,cp,actual=latest(v)
   if actual['H'+str(h)]==200:
    export=D/'exports'/v/('H'+str(h));export.mkdir(parents=True,exist_ok=True)
    shutil.copy2(cp,export/'checkpoint.pt')
    write(export/'EXPORT.json',dict(variant=v,H=h,phase_updates=actual,checkpoint=dict(path=str(export/'checkpoint.pt'),sha256=sha(export/'checkpoint.pt')),protocol_sha256=sha(D/'PROTOCOL.json'),final_all600=all(actual['H'+str(x)]==200 for x in [1,5,10]),formal_SR=None,physics_source=cfg['position_solver']))
    if v=='M0' and all(actual['H'+str(x)]==200 for x in [1,5,10]):
     write(D/'FORMAL_QAT_READY.json',dict(phase='requires_final_teacher_calibration',teacher=read(export/'EXPORT.json'),profiles=['FP16','W8A8'],recipes=['ordinary','contact'],old178_update_recipe_is_separate=True))
   if result.get('actual_optimizer_updates_this_block',0)==0 and not result.get('complete'):
    raise RuntimeError('No valid full-batch updates in owned block; repair required before automatic repeat')
  counts={v:latest(v)[3] for v in cfg['variants']}
  if all(all(c['H'+str(h)]==200 for h in [1,5,10]) for c in counts.values()):
   save(phase='all_matched_float600_complete',float_counts=counts,formal_SR=None);break
except BaseException as error:
 save(phase='requires_repair',error=repr(error),traceback=traceback.format_exc());raise
finally:
 if child and child.poll() is None:
  child.terminate()
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:child.kill();child.wait()
 if paused:
  pid,identity=paused;p=process(pid)
  if p and p['start']==identity['start']:os.kill(pid,signal.SIGCONT)
 if watchdog and watchdog.poll() is None:watchdog.terminate();watchdog.wait(timeout=10)
