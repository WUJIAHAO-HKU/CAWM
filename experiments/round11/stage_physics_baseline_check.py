"""CPU predictor identity check; no GPU/SDK launch and no mainline edits."""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly';D=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/physics-baseline-separation-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    try:s.stat(D)
    except IOError:mkdir(s,D)
    else:raise RuntimeError('Preserve existing physics-baseline check')
    name='check_physics_baseline_separation_cpu.py';raw=(HERE/name).read_bytes();compile(raw,name,'exec')
    with s.open(D+'/'+name,'wb') as f:f.write(raw)
    with s.open(D+'/SOURCE_BINDING.json','w') as f:f.write(json.dumps(dict(source_sha256=hashlib.sha256(raw).hexdigest(),formal=False),indent=2))
    code="from pathlib import Path;import subprocess,json,os;D=Path(%r);p=subprocess.Popen(['timeout','--signal=INT','900',%r,'-u',str(D/%r)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=(D/'check.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);v=dict(pid=p.pid,root=str(D));(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%(D,P+'/envs/isaac-glibc235/bin/python',name)
    result=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
    (HERE/'PHYSICS_BASELINE_SEPARATION_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
finally:s.close();c.close()
