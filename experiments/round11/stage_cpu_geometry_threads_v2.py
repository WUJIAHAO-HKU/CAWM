"""Bundle an existing pure-Python profiler dependency; no package install."""
from pathlib import Path
import hashlib,importlib.util,json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly';D=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/full-rate-geometry-CPU-threads-v2'
spec=importlib.util.find_spec('threadpoolctl')
module=Path(spec.origin) if spec is not None else Path('C:/Anaconda/envs/forgery/Lib/site-packages/threadpoolctl.py')
assert module.suffix=='.py'
files={'benchmark_full_rate_geometry_threads.py':(HERE/'benchmark_full_rate_geometry_threads.py').read_bytes(),'threadpoolctl.py':module.read_bytes()}
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    try:s.stat(D)
    except IOError:mkdir(s,D)
    else:raise RuntimeError('Preserve existing thread benchmark')
    for name,raw in files.items():
        compile(raw,name,'exec')
        with s.open(D+'/'+name,'wb') as f:f.write(raw)
    with s.open(D+'/SOURCE_MANIFEST.json','w') as f:f.write(json.dumps(dict(files={k:hashlib.sha256(v).hexdigest() for k,v in files.items()},
        profiler_dependency='Existing local pure-Python threadpoolctl module; no scientific runtime modified'),indent=2))
    code="from pathlib import Path;import subprocess,json,os;D=Path(%r);p=subprocess.Popen(['timeout','--signal=INT','300',%r,'-u',str(D/'benchmark_full_rate_geometry_threads.py')],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=(D/'check.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);v=dict(pid=p.pid,root=str(D));(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%(D,P+'/envs/isaac-glibc235/bin/python')
    out=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
    (HERE/'CPU_GEOMETRY_THREADS_V2_DEPLOY.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out))
finally:s.close();c.close()
