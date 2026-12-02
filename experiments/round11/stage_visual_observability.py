"""Stage camera-kinematics QA on CPU while the native GPU kernel compiles."""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly';R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/visual-observability-MPPI-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    try:s.stat(D)
    except IOError:mkdir(s,D)
    else:raise RuntimeError('Preserve existing observability candidate')
    files={}
    for name in ['visual_observability_mppi.py','check_visual_observability_cpu.py']:
        raw=(HERE/name).read_bytes();compile(raw,name,'exec')
        with s.open(D+'/'+name,'wb') as f:f.write(raw)
        files[name]=hashlib.sha256(raw).hexdigest()
    with s.open(D+'/SOURCE_MANIFEST.json','w') as f:f.write(json.dumps(dict(files=files),indent=2))
    launch='\n'.join(['cd '+P,'source scripts/local_runtime.sh','export CUDA_VISIBLE_DEVICES=""',
        'export LD_LIBRARY_PATH="'+P+'/Mini/training/graphics:${LD_LIBRARY_PATH:-}"',
        'export PYTHONPATH="'+P+':'+P+'/Mini:'+P+'/src"',
        'exec '+P+'/envs/isaac-glibc235/bin/python -u '+D+'/check_visual_observability_cpu.py'])
    code="from pathlib import Path;import subprocess,json;D=Path(%r);p=subprocess.Popen(['bash','-c',%r],stdout=(D/'check.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);v=dict(pid=p.pid,root=str(D));(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%(D,launch)
    out=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
    (HERE/'VISUAL_OBSERVABILITY_DEPLOY.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out))
finally:s.close();c.close()
