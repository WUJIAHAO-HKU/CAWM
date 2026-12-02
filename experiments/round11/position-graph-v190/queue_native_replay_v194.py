"""Bridge a passed full-chain GPU proof into a bounded native replay queue."""
from pathlib import Path
import hashlib,json,os,shlex,sys,time,traceback
D=Path(__file__).resolve().parent;L=D.parent;sys.path.insert(0,str(L))
from transfer_public_targets import connection,mkdir,read
from transfer_completed_native import execute
A='/opt/qawm-contact/round11/position-graph-v190'
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
N=S+'/position-graph-qualification-v194'
def digest(b):return hashlib.sha256(b).hexdigest()
def save(**kw):
 kw.update(epoch=time.time(),pid=os.getpid());p=D/'NATIVE_REPLAY_QUEUE_V194.json';q=p.with_suffix('.pending');q.write_text(json.dumps(kw,indent=2));q.replace(p)
def read_bytes(s,path):
 with s.open(path,'rb') as f:return f.read()
def main():
 deadline=time.time()+2*3600
 while time.time()<deadline:
  a=connection('10.103.9.37',50791)
  try:
   s=a.open_sftp();status=read(s,A+'/GPU_SLOT_R4_STATUS.json')
   try:proof_bytes=read_bytes(s,A+'/H10_GPU_R4_COMPARISON.json')
   except FileNotFoundError:proof_bytes=None
   if proof_bytes is not None:
    proof=json.loads(proof_bytes);assert proof['all_passed'],'Full-chain comparison rejected'
    files={'H10_GPU_R4_COMPARISON.json':proof_bytes,'GPU_BENCHMARK.json':read_bytes(s,A+'/GPU_BENCHMARK.json'),
           'QUALIFICATION_SOURCE_FILES_R4.json':read_bytes(s,A+'/SOURCE_FILES_R4.json')}
    sources=json.loads(files['QUALIFICATION_SOURCE_FILES_R4.json'])
    for name in ['instance_position_graph.py','tensor_projection.py']:
     files[name]=read_bytes(s,A+'/'+name);assert digest(files[name])==sources[name]
    for name in ['native_replay_v194.py','native_qualification_owner_v194.py']:files[name]=(D/name).read_bytes()
    break
   if status['phase']=='requires_repair':raise RuntimeError('GPU qualification stopped: '+str(status.get('error')))
   save(phase='waiting_bound_full_H10_GPU_proof',qualifier=status)
  finally:a.close()
  time.sleep(30)
 else:raise TimeoutError('Bounded proof wait expired; no scientific jobs stopped')
 n=connection('219.223.181.7',25118)
 try:
  s=n.open_sftp();mkdir(s,N)
  for name,data in files.items():
   path=N+'/'+name
   try:old=read_bytes(s,path)
   except FileNotFoundError:old=None
   if old is not None:assert old==data,'Do not overwrite prior replay source: '+name
   else:
    with s.open(path,'wb') as f:f.write(data)
  manifest=json.dumps({name:digest(data) for name,data in files.items()},indent=2).encode()
  try:old=read_bytes(s,N+'/SOURCE_FILES.json')
  except FileNotFoundError:old=None
  if old is not None:assert old==manifest
  else:
   with s.open(N+'/SOURCE_FILES.json','wb') as f:f.write(manifest)
  code='''from pathlib import Path
import json,os,subprocess,time
D=Path(%r);p=D/'START.json'
if p.exists():
 print(p.read_text())
else:
 with (D/'owner.log').open('ab') as log:
  c=subprocess.Popen(['/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python','-u',str(D/'native_qualification_owner_v194.py')],stdout=log,stderr=log,start_new_session=True,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
 r=dict(pid=c.pid,epoch=time.time(),entry=str(D/'native_qualification_owner_v194.py'));p.write_text(json.dumps(r));print(json.dumps(r))
'''%N
  start=json.loads(execute(n,'python3 -c '+shlex.quote(code),timeout=15))
  save(phase='native_replay_queued_after_current_episode',start=start,full_H10_proof=proof,
       source_manifest_sha256=digest(manifest),native_directory=N,current_live_episode_unchanged=True)
 finally:n.close()
if __name__=='__main__':
 try:main()
 except BaseException as e:save(phase='requires_repair',error=repr(e),traceback=traceback.format_exc());raise
