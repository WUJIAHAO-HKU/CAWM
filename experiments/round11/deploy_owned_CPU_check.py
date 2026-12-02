"""Deploy one bounded standalone CPU check with source/owner receipts."""
from pathlib import Path
import argparse,hashlib,json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly';R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
p=argparse.ArgumentParser();p.add_argument('--script',required=True);p.add_argument('--folder',required=True);p.add_argument('--timeout',type=int,default=300);p.add_argument('--helper',action='append',default=[]);a=p.parse_args()
assert Path(a.script).name==a.script and a.script.endswith('.py') and '/' not in a.folder and '\\' not in a.folder and a.folder not in ['.','..']
D=R+'/'+a.folder;c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    try:s.stat(D)
    except IOError:mkdir(s,D)
    else:raise RuntimeError('Keep existing standalone check')
    raw=(HERE/a.script).read_bytes();compile(raw,a.script,'exec')
    with s.open(D+'/'+a.script,'wb') as f:f.write(raw)
    binding=dict(file=a.script,sha256=hashlib.sha256(raw).hexdigest(),scope='CPU-only engineering check; no task actions or optimizer updates')
    with s.open(D+'/SOURCE_BINDING.json','w') as f:f.write(json.dumps(binding,indent=2))
    helpers={}
    for name in a.helper:
        assert Path(name).name==name and name.endswith('.py')
        value=(HERE/name).read_bytes();compile(value,name,'exec')
        with s.open(D+'/'+name,'wb') as f:f.write(value)
        helpers[name]=hashlib.sha256(value).hexdigest()
    with s.open(D+'/HELPER_BINDINGS.json','w') as f:f.write(json.dumps(helpers,indent=2))
    code=r'''from pathlib import Path
import json,subprocess,os
D=Path(%r)
p=subprocess.Popen(['timeout','--signal=INT',%r,%r,'-u',str(D/%r)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=(D/'check.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,root=str(D));(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''%(D,str(a.timeout),P+'/envs/isaac-glibc235/bin/python',a.script)
    out=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
    (HERE/(a.folder+'-DEPLOY.json')).write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out))
finally:s.close();c.close()
