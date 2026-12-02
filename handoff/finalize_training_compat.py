from pathlib import Path
import hashlib,json,sys
D=Path(__file__).resolve().parent;V=D/'training_compat_v4'
sys.path.insert(0,str(V))
from remote_io import connect
manifest=json.loads((V/'files.json').read_text(encoding='utf-8'))
for name,row in manifest.items():
    p=V/name
    assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],name
report=json.loads((V/'validation.json').read_text())
assert report['passed'] and len(report['tests'])==27
c=connect();s=c.open_sftp();uploads={}
for name in ('QAWM_Contact_Project_Handoff.docx','paths.json'):
    p=D/name;remote='/root/blockdata/qawm-paper-results/handoff/'+name
    s.put(str(p),remote)
    with s.open(remote,'rb') as stream:remote_sha=hashlib.sha256(stream.read()).hexdigest()
    assert remote_sha==hashlib.sha256(p.read_bytes()).hexdigest()
    uploads[name]=dict(remote=remote,sha256=remote_sha)
c.close()
(D/'training_compat_delivery.json').write_text(json.dumps(dict(verified_files=len(manifest),tests_passed=27,uploads=uploads),indent=2),encoding='utf-8')
print(json.dumps(dict(verified_files=len(manifest),tests_passed=27,uploaded=list(uploads))))
