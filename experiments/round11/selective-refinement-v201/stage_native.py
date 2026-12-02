"""Stage an immutable, bounded recorded-input comparison on the native host."""
from pathlib import Path
import hashlib,json,shlex,sys
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D.parent))
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute
version=sys.argv[1]
assert version in ['203','204','205']
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
N=S+'/selective-refinement-qualification-v'+version
names=['native_replay_v'+version+'.py','native_qualification_owner_v'+version+'.py',
 'position_rowwise.py','position_cache.py','selective_refinement.py','predictor_substep_candidate.py',
 'GPU_ROWWISE_COMPARISON_R3.json','SOURCE_FILES_R3.json']
c=connection('219.223.181.7',25118)
try:
 s=c.open_sftp();mkdir(s,N);manifest={}
 for name in names:
  data=(D/name).read_bytes();p=N+'/'+name
  try:
   with s.open(p,'rb') as f:old=f.read()
  except FileNotFoundError:old=None
  if old is not None:assert old==data,name
  else:
   with s.open(p,'wb') as f:f.write(data)
  manifest[name]=hashlib.sha256(data).hexdigest()
 data=json.dumps(manifest,indent=2).encode();p=N+'/SOURCE_FILES.json'
 try:
  with s.open(p,'rb') as f:old=f.read()
 except FileNotFoundError:old=None
 if old is not None:assert old==data
 else:
  with s.open(p,'wb') as f:f.write(data)
 s.close()
 code='''from pathlib import Path
import json,subprocess,os,time
D=Path(%r);start=D/'START.json'
if start.exists():print(start.read_text())
else:
 with (D/'owner.log').open('ab') as log:
  p=subprocess.Popen(['/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python','-u',str(D/%r)],stdout=log,stderr=log,start_new_session=True,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
 info=dict(pid=p.pid,epoch=time.time(),entry=str(D/%r));start.write_text(json.dumps(info));print(json.dumps(info))
'''%(N,names[1],names[1])
 result=execute(c,'python3 -c '+shlex.quote(code),timeout=30)
 (D/('NATIVE_QUALIFICATION_START_V'+version+'.json')).write_text(result,encoding='utf-8');print(result)
finally:c.close()
