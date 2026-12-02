from pathlib import Path
import hashlib,json,shlex,paramiko
D=Path(__file__).resolve().parent;R='/root/qawm-supplement-v13-20261108';PY='/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python'
c=paramiko.SSHClient();c.load_system_host_keys();c.connect('ssh-cn-huabei1.ebcloud.com',port=32914,username='root',key_filename=str(Path.home()/'.ssh/id_rsa'),timeout=25);s=c.open_sftp()
def run(cmd):
 _,o,e=c.exec_command(cmd,timeout=300);a=o.read().decode();b=e.read().decode();assert o.channel.recv_exit_status()==0,a+b;return a
try:s.mkdir(R)
except IOError:s.stat(R)
paths=[p for p in sorted(D.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in ['SERVER_SYNC.json','FILES.json','REMOTE_VALIDATION.json','VALIDATION.json','remote.log']]
paths.extend(D.parent/n for n in ['QAWM_Contact_Project_Handoff.docx','paths.json'])
need=sum(p.stat().st_size for p in paths);free=int(run('df -B1 --output=avail /root | tail -1').strip());assert free>need+8_000_000,(free,need)
try:
 with s.open(R+'/FILES.json') as f:previous=json.load(f)
except IOError:previous={}
manifest={}
for p in paths:
 rel=p.relative_to(D).as_posix() if p.is_relative_to(D) else p.name;parent=R
 for part in Path(rel).parts[:-1]:
  parent+='/'+part
  try:s.mkdir(parent)
  except IOError:pass
 manifest[rel]=dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
 if previous.get(rel)!=manifest[rel]:s.put(str(p),R+'/'+rel)
(D/'FILES.json').write_text(json.dumps(manifest,indent=2));s.put(str(D/'FILES.json'),R+'/FILES.json')
code="from pathlib import Path;import json,hashlib;p=Path('.');d=json.loads((p/'FILES.json').read_text());assert all(hashlib.sha256((p/n).read_bytes()).hexdigest()==v['sha256'] for n,v in d.items());print('HASH_PASS',len(d))"
log=run('cd '+R+' && '+PY+' -c '+shlex.quote(code)+' && '+PY+' verify.py')
print(log);(D/'remote.log').write_text(log);s.get(R+'/VALIDATION.json',str(D/'REMOTE_VALIDATION.json'))
receipt=dict(status='PASS',remote=R,files_verified=len(manifest),bytes_uploaded=need,validation=json.loads((D/'REMOTE_VALIDATION.json').read_text()))
(D/'SERVER_SYNC.json').write_text(json.dumps(receipt,indent=2));s.put(str(D/'SERVER_SYNC.json'),R+'/SERVER_SYNC.json');s.close();c.close()
