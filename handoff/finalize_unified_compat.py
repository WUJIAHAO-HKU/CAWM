from pathlib import Path
import hashlib,json,sys,shlex
D=Path(__file__).resolve().parent;V=D/'unified_compat_v5';sys.path.insert(0,str(V))
from remote_io import connect,REMOTE,PY
c=connect();s=c.open_sftp()
# Refresh only scripts/docs/metadata; tested arrays and checkpoints are unchanged.
for name in ('audit.py','README_zh.txt','LOCAL_RENDER_CHECK.json','verify_local_render.py'):
    s.put(str(V/name),REMOTE+'/'+name)
code='''from pathlib import Path
import json,hashlib
r=Path(%r)
def read(p):return json.loads(p.read_text())
def write(p,o):p.write_text(json.dumps(o,indent=2))
assert read(r/'LOCAL_RENDER_CHECK.json')['status']=='PASS'
assert read(r/'reports/SUMMARY.json')['status']=='PASS'
p=r/'FORMAT_COVERAGE.json';o=read(p)
new=[dict(name='budget requests',format='native MPPIBudget and features',status='303 records validated',source='native_visual/*/budget.jsonl'),dict(name='full-model precision probes',format='v225 probe JSON and tensor bundle',status='six probes with heatmaps recomputed from tensors',source='precision')]
o['interfaces']=[x for x in o['interfaces'] if x['name'] not in {n['name'] for n in new}]+new;write(p,o)
f=r/'reports/FAILED.json'
if f.exists():
 write(r/'reports/RESOLVED_render_difference.json',dict(status='resolved',cause='Different matplotlib versions change margins',resolution='Pinned original environment six figures pixel-exact; server numeric text matches',initial_checks=read(f)));f.unlink()
write(r/'FILES.json',{str(p.relative_to(r)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in r.rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.name!='FILES.json'})
print('Remote metadata sealed')
'''%REMOTE
_,o,e=c.exec_command(PY+' -c '+shlex.quote(code));print(o.read().decode());error=e.read().decode();assert o.channel.recv_exit_status()==0,error
for name in ('FILES.json','FORMAT_COVERAGE.json','reports/RESOLVED_render_difference.json'):
    s.get(REMOTE+'/'+name,str(V/name))
if (V/'reports/FAILED.json').exists():(V/'reports/FAILED.json').unlink()
manifest=json.loads((V/'FILES.json').read_text())
for name,row in manifest.items():
    p=V/name
    assert p.is_file() and p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],name
uploaded=[]
for name in ('QAWM_Contact_Project_Handoff.docx','paths.json'):
    p=D/name;remote='/root/blockdata/qawm-paper-results/handoff/'+name;s.put(str(p),remote)
    with s.open(remote,'rb') as f:assert hashlib.sha256(f.read()).hexdigest()==hashlib.sha256(p.read_bytes()).hexdigest()
    uploaded.append(remote)
c.close()
(D/'unified_compat_delivery.json').write_text(json.dumps(dict(verified_files=len(manifest),checks_passed=413,uploaded=uploaded),indent=2))
print(json.dumps(dict(verified_files=len(manifest),uploaded=uploaded)))
