from pathlib import Path
import hashlib,json,shlex
import paramiko
D=Path(__file__).resolve().parent;R='/root/qawm-paper-update-v12-20261107';PY='/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python'
c=paramiko.SSHClient();c.load_system_host_keys();c.connect('ssh-cn-huabei1.ebcloud.com',port=32914,username='root',key_filename=str(Path.home()/'.ssh/id_rsa'),timeout=25);s=c.open_sftp()
def run(cmd):
 _,o,e=c.exec_command(cmd,timeout=300);a=o.read().decode();b=e.read().decode();code=o.channel.recv_exit_status()
 if code:raise RuntimeError(a+b)
 return a
try:s.mkdir(R)
except IOError:s.stat(R)
files={};paths=[]
for p in sorted(D.rglob('*')):
 if not p.is_file() or '__pycache__' in p.parts or 'recomputed' in p.parts or p.name in ['FILES.json','SERVER_SYNC.json','remote.log','REMOTE_VALIDATION.json','UPSTREAM_VALIDATION.json']:continue
 paths.append(p)
needed=sum(p.stat().st_size for p in paths)
free=int(run("df -B1 --output=avail /root | tail -1").strip())
assert free>needed+8_000_000,(free,needed)
for p in paths:
 rel=p.relative_to(D).as_posix();parent=R
 for part in Path(rel).parts[:-1]:
  parent+='/'+part
  try:s.mkdir(parent)
  except IOError:pass
 s.put(str(p),R+'/'+rel);files[rel]=dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
(D/'FILES.json').write_text(json.dumps(files,indent=2));s.put(str(D/'FILES.json'),R+'/FILES.json')
check="from pathlib import Path;import json,hashlib;p=Path('.');d=json.loads((p/'FILES.json').read_text());assert all(hashlib.sha256((p/k).read_bytes()).hexdigest()==v['sha256'] for k,v in d.items());print('FILES_MATCH',len(d))"
log=run('cd '+R+' && '+PY+' -c '+shlex.quote(check)+' && '+PY+' verify.py --render')
(D/'remote.log').write_text(log,encoding='utf-8');print(log)
s.get(R+'/recomputed/VALIDATION.json',str(D/'REMOTE_VALIDATION.json'))
up={}
for key,path in [('Figure6','/root/qawm-ablation-single-v10-20261107'),('Figure7','/root/qawm-budget-grid-v11-20261107')]:
 result=run('cd '+path+' && '+PY+' verify.py --render');print(key,result[-1000:])
 with s.open(path+'/recomputed/VALIDATION.json') as f:up[key]=dict(remote=path,validation=json.load(f))
 assert up[key]['validation']['status']=='PASS'
(D/'UPSTREAM_VALIDATION.json').write_text(json.dumps(up,indent=2));s.put(str(D/'UPSTREAM_VALIDATION.json'),R+'/UPSTREAM_VALIDATION.json')
handoff={}
for name in ['QAWM_Contact_Project_Handoff.docx','paths.json']:
 p=D.parent/name;s.put(str(p),R+'/'+name)
 with s.open(R+'/'+name,'rb') as f:h=hashlib.sha256(f.read()).hexdigest()
 assert h==hashlib.sha256(p.read_bytes()).hexdigest();handoff[name]=dict(path=R+'/'+name,sha256=h)
receipt=dict(status='PASS',remote=R,files_verified=len(files),uploaded_bytes=needed,validation=json.loads((D/'REMOTE_VALIDATION.json').read_text()),upstream=up,handoff=handoff)
(D/'SERVER_SYNC.json').write_text(json.dumps(receipt,indent=2));s.put(str(D/'SERVER_SYNC.json'),R+'/SERVER_SYNC.json');print('SYNC_PASS',len(files));s.close();c.close()
