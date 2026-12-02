from pathlib import Path
import hashlib,json,stat,shlex
import paramiko
D=Path(__file__).resolve().parent;R='/root/qawm-budget-grid-v11-20261107';PY='/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python'
c=paramiko.SSHClient();c.load_system_host_keys();c.connect('ssh-cn-huabei1.ebcloud.com',port=32914,username='root',key_filename=str(Path.home()/'.ssh/id_rsa'),timeout=25);s=c.open_sftp()
try:s.mkdir(R)
except IOError:s.stat(R)
files={}
for p in sorted(D.rglob('*')):
 if not p.is_file() or '__pycache__' in p.parts or 'recomputed' in p.parts or p.name in ['SERVER_SYNC.json','FILES.json','remote.log']:continue
 rel=p.relative_to(D).as_posix();parts=Path(rel).parts[:-1];parent=R
 for part in parts:
  parent+='/'+part
  try:s.mkdir(parent)
  except IOError:pass
 s.put(str(p),R+'/'+rel);files[rel]=dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
(D/'FILES.json').write_text(json.dumps(files,indent=2),encoding='utf-8');s.put(str(D/'FILES.json'),R+'/FILES.json')
verify_hashes="from pathlib import Path;import json,hashlib;p=Path('.');f=json.loads((p/'FILES.json').read_text());assert all(hashlib.sha256((p/n).read_bytes()).hexdigest()==v['sha256'] for n,v in f.items());print('FILES_MATCH',len(f))"
cmd='cd '+R+' && '+PY+' -c '+shlex.quote(verify_hashes)+' && '+PY+' verify.py --render'
_,o,e=c.exec_command(cmd,timeout=180);stdout=o.read().decode();stderr=e.read().decode();code=o.channel.recv_exit_status()
(D/'remote.log').write_text(stdout+'\n'+stderr,encoding='utf-8');print(stdout);print(stderr[-1200:]);assert code==0,code
s.get(R+'/recomputed/VALIDATION.json',str(D/'REMOTE_VALIDATION.json'))
report=json.loads((D/'REMOTE_VALIDATION.json').read_text())
uploads={}
for name in ['QAWM_Contact_Project_Handoff.docx','paths.json']:
 p=D.parent/name;destination=R+'/'+name;s.put(str(p),destination)
 with s.open(destination,'rb') as f:remotehash=hashlib.sha256(f.read()).hexdigest()
 assert remotehash==hashlib.sha256(p.read_bytes()).hexdigest();uploads[name]=dict(path=destination,sha256=remotehash)
receipt=dict(status='PASS',origin='reconstructed_budget_grid_endpoint_and_timing_fixture',server='ssh-cn-huabei1.ebcloud.com:32914',remote=R,files_verified=len(files),validation=report,handoff=uploads)
(D/'SERVER_SYNC.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8');s.put(str(D/'SERVER_SYNC.json'),R+'/SERVER_SYNC.json')
print(json.dumps(receipt));s.close();c.close()
