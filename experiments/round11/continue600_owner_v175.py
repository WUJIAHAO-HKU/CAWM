"""One exclusive GPU owner; preserve existing transaction, then rotate work."""
from pathlib import Path
import hashlib,json,os,signal,subprocess,time,traceback,shutil,fcntl,shlex
D=Path(__file__).resolve().parent;B=Path('/opt/qawm-contact');N=B/'round11/fixed10-grasp-repaired-v2'
Q=N/'QAT-fixed10-v44';PY=B/'envs/train/bin/python'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
 p=Path(p);tmp=p.with_suffix(p.suffix+'.pending');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(p)
def process(pid):
 p=Path('/proc')/str(pid)
 try:
  stat=(p/'stat').read_text().rsplit(')',1)[1].split()
  return dict(cmd=(p/'cmdline').read_text().replace('\x00',' '),state=stat[0],start=stat[19])
 except FileNotFoundError:return None
state=dict(pid=os.getpid(),gpu=1,target_float_total=600,target_QAT_per_recipe=600)
def save(**kw):
 state.update(kw,epoch=time.time());write(D/'OWNER_STATUS.json',state)
def compact(p):
 if not Path(p).exists():return {}
 r=read(p);return {k:r[k] for k in ['phase','pid','complete','phase_updates','actual_optimizer_updates_this_block',
  'actual_qat_optimizer_updates','profile_updates','error','elapsed_s','pending_effective_batch_samples'] if k in r}
child=None;stopped_owner=None
deadline=time.time()+7*86400
def terminate(*_):raise KeyboardInterrupt('Owned continuation requested to stop')
signal.signal(signal.SIGTERM,terminate)
signal.signal(signal.SIGALRM,terminate);signal.alarm(7*86400)
lock=(D/'owner.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
try:
 config=read(D/'PROTOCOL.json')
 for name,binding in read(D/'SOURCE_FILES.json').items():
  if sha(D/name)!=binding:raise RuntimeError('Continuation source changed: '+name)
 # The previous owner must finish its GPU transaction, not be killed with its child.
 handoff=D/'HANDOFF_COMPLETE.json'
 if not handoff.exists():
  old=read(Q/'OWNER_STATUS.json');owner=process(old['pid']);worker=process(old['worker_pid'])
  if not owner or 'qualified-QAT-owner-v112/fixed10_qat_owner_qualified_v108.py' not in owner['cmd']:
   raise RuntimeError('Original QAT owner identity changed')
  if not worker or 'launch_qualified_qat_v108.py' not in worker['cmd']:
   raise RuntimeError('Original QAT worker identity changed')
  write(D/'HANDOFF_START.json',dict(old_owner=old['pid'],old_worker=old['worker_pid'],owner_identity=owner,worker_identity=worker,epoch=time.time()))
  os.kill(old['pid'],signal.SIGSTOP);stopped_owner=(old['pid'],owner)
  while time.time()<deadline:
   current=process(old['worker_pid'])
   if not current or current['state']=='Z':break
   if current['start']!=worker['start']:raise RuntimeError('Worker identity changed during handoff')
   save(phase='waiting_current_QAT_block_checkpoint',adopted_worker_pid=old['worker_pid'],
    actual_QAT=compact(Q/'fit/status.json'),float_counts={v:dict(H1=100,H5=100,H10=100) for v in config['variants']})
   time.sleep(15)
  else:raise TimeoutError('Continuation handoff wall bound')
  actual=read(Q/'fit/status.json')
  if actual['phase'] not in ['bounded_incomplete','complete']:raise RuntimeError('Original QAT block failed: '+str(actual.get('error',actual['phase'])))
  now=process(old['pid'])
  if now and now['start']==owner['start']:
   os.kill(old['pid'],signal.SIGTERM);os.kill(old['pid'],signal.SIGCONT)
   for _ in range(100):
    p=process(old['pid'])
    if not p or p['state']=='Z':break
    time.sleep(.1)
   else:raise RuntimeError('Original supervisor did not exit after child completed')
  stopped_owner=None
  parent=D/'qat-parent';parent.mkdir(exist_ok=True)
  for name in ['paired-resume.pt','ordinary-checkpoint.pt','contact-checkpoint.pt','status.json','protocol.json']:
   if (Q/'fit'/name).exists():shutil.copy2(Q/'fit'/name,parent/name)
  write(handoff,dict(epoch=time.time(),original_QAT_status=compact(Q/'fit/status.json'),
   paired_resume=dict(path=str(parent/'paired-resume.pt'),sha256=sha(parent/'paired-resume.pt')),
   current_worker_finished_naturally=True,all_original_checkpoints_preserved=True))
 import torch
 torch.set_num_threads(1)
 def latest(v):
  candidates=[Path(config['parents'][v]['checkpoint']['path'])]+list((D/'runs'/v).glob('H*/checkpoint.pt'))
  result=[]
  for p in candidates:
   payload=torch.load(p,map_location='cpu',weights_only=True);counts=payload['resume']['phase_updates']
   result.append((sum(counts.values()),p.stat().st_mtime,p,dict(counts)))
  return max(result,key=lambda x:(x[0],x[1]))
 # The live owner heartbeat omits command. Recover the exact adopted argv from
 # the immutable handoff receipt instead of relying on a mutable status field.
 base_QAT=shlex.split(read(D/'HANDOFF_START.json')['worker_identity']['cmd'])
 if 'launch_qualified_qat_v108.py' not in base_QAT[2] or base_QAT[base_QAT.index('--stage')+1]!='fit':
  raise RuntimeError('Handoff did not capture the expected paired QAT fit command')
 if base_QAT[base_QAT.index('--teacher-sha')+1]!=config['QAT']['teacher']['sha256']:
  raise RuntimeError('Captured QAT teacher differs from continuation protocol')
 args_QAT=base_QAT[3:]
 def setarg(args,key,value):
  args=list(args)
  if key in args:args[args.index(key)+1]=str(value)
  else:args.extend([key,str(value)])
  return args
 def work(command,out,kind):
  global child
  save(phase='running_'+kind,command=command,output=str(out))
  out.mkdir(parents=True,exist_ok=True)
  with (out/'worker.log').open('ab') as log:
   child=subprocess.Popen(command,cwd=str(B),env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
   started=time.time()
   while child.poll() is None:
    save(phase='running_'+kind,worker_pid=child.pid,actual_status=compact(out/'status.json'))
    if time.time()-started>3000:raise TimeoutError('Continuation bounded worker exceeded hard limit')
    time.sleep(15)
  if child.returncode:raise RuntimeError('Worker failed '+str(child.returncode)+': '+str(out/'worker.log'))
  child=None
 for cycle in range(1000):
  if time.time()>deadline:raise TimeoutError('Continuation seven-day wall bound')
  counts={v:latest(v)[3] for v in config['variants']}
  save(cycle=cycle,float_counts=counts)
  for v in config['variants']:
   _,_,checkpoint,counts_v=latest(v)
   todo=[h for h in [1,5,10] if counts_v['H'+str(h)]<200]
   if not todo:continue
   h=todo[0];out=D/'runs'/v/('H'+str(h))
   entry=N/('entry-finite-gradient-v40' if v=='A3' else 'entry')/'train_full_joint.py'
   command=[str(PY),'-u',str(D/'launch.py'),'float',str(entry),
    '--model-source',str(B/'round11/matched-contact-campaign-v5-visual-reference/source'),
    '--model-source-sha','7bd396b268362556aa4ee292730128de95715b1e2e9a8f60cf77ca8e1cc56021',
    '--runtime',str(B/'round11/integrated-release-v7-margin2'),'--runtime-sha','794f46c9485326fcd61e96a3075dbafc6ddafd028435dbef9316431001393624',
    '--seed','0','--device','cuda','--gpu','1','--phase','joint','--horizon',str(h),'--burn-in','3',
    '--variant',v,'--output',str(out),'--max-seconds','1800','--development-only','--development-updates','200','--development-batch','4','--resume',str(checkpoint)]
   if v!='M0':command+=['--variant-source',str(N/'ablation_variants.py'),'--variant-sha',sha(N/'ablation_variants.py')]
   for name,binding in config['data']['manifests'].items():command+=['--'+name,binding['path'],'--'+name+'-sha',binding['sha256']]
   save(variant=v,H=h);work(command,out,'float')
   _,_,cp,newcounts=latest(v)
   if all(newcounts['H'+str(h)]==200 for h in [1,5,10]):
    export=D/'exports'/v;export.mkdir(parents=True,exist_ok=True)
    shutil.copy2(cp,export/'checkpoint.pt')
    write(export/'EXPORT.json',dict(variant=v,actual_new_data_phase_updates=newcounts,
     checkpoint=dict(path=str(export/'checkpoint.pt'),sha256=sha(export/'checkpoint.pt')),parent=config['parents'][v]['checkpoint'],
     target_reached=True,heldout_SR=None,protocol_sha256=sha(D/'PROTOCOL.json')))
  out=D/'qat-fit';qs=compact(out/'status.json')
  if not qs.get('complete',False):
   resume=out/'paired-resume.pt'
   if not resume.exists():resume=D/'qat-parent/paired-resume.pt'
   args=list(args_QAT)
   for k,val in [('--output',out),('--resume',resume),('--max-seconds',1800),('--gpu',1)]:args=setarg(args,k,val)
   command=[str(PY),'-u',str(D/'launch.py'),'qat',str(D/'qat-source/train_task_qat.py'),*args]
   save(variant='QAT',H=None);work(command,out,'QAT')
  counts={v:latest(v)[3] for v in config['variants']};qs=compact(out/'status.json')
  save(float_counts=counts,actual_QAT=qs)
  if all(all(c['H'+str(h)]==200 for h in [1,5,10]) for c in counts.values()) and qs.get('complete'):
   save(phase='all_600_update_training_completed',success_rate=None);break
 else:raise RuntimeError('Continuation cycle bound exceeded')
except BaseException as error:
 save(phase='requires_repair',error=repr(error),traceback=traceback.format_exc());raise
finally:
 if child is not None and child.poll() is None:
  child.terminate()
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:child.kill();child.wait()
 if stopped_owner:
  pid,old=stopped_owner;p=process(pid)
  if p and p['start']==old['start']:os.kill(pid,signal.SIGCONT)
