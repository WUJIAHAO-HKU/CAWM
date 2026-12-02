"""Apply frozen criteria automatically after both owned GPU workers exit."""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
D='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/resolved-accuracy-core-fusion-v2'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    name='compare_resolved_accuracy_fusion.py';raw=(HERE/name).read_bytes();compile(raw,name,'exec')
    with s.open(D+'/'+name,'wb') as f:f.write(raw)
    value=dict(source_sha256=hashlib.sha256(raw).hexdigest(),frozen_criteria_sha256=hashlib.sha256(s.open(D+'/RESOLUTION_CRITERIA.json','rb').read()).hexdigest(),
        scope='New comparison source applies criteria frozen before worker launch; no input/source/criteria replacement')
    with s.open(D+'/COMPARISON_SOURCE_BINDING.json','w') as f:f.write(json.dumps(value,indent=2))
    queue=r'''from pathlib import Path
import hashlib,json,os,subprocess,time
D=Path(%r);start=time.time()
while time.time()-start<2400:
 p=D/'OWNER.json';v=json.loads(p.read_text())
 if v['phase']=='failed':raise RuntimeError('GPU comparison worker failed; keep actual records:'+str(v))
 if v['phase']=='workers_complete_comparison_pending':break
 time.sleep(10)
else:raise TimeoutError('Bounded wait for numerical workers expired')
binding=json.loads((D/'COMPARISON_SOURCE_BINDING.json').read_text())
assert hashlib.sha256((D/'compare_resolved_accuracy_fusion.py').read_bytes()).hexdigest()==binding['source_sha256']
assert hashlib.sha256((D/'RESOLUTION_CRITERIA.json').read_bytes()).hexdigest()==binding['frozen_criteria_sha256']
result=subprocess.run([%r,str(D/'compare_resolved_accuracy_fusion.py')],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=(D/'comparison.log').open('ab'),stderr=subprocess.STDOUT,timeout=120)
(D/'COMPARISON_TERMINAL.json').write_text(json.dumps(dict(returncode=result.returncode,epoch=time.time(),formal_task_success_claimed=False),indent=2))
'''%(D,'/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python')
    compile(queue,'queue_comparison.py','exec')
    with s.open(D+'/queue_comparison.py','w') as f:f.write(queue)
    code="from pathlib import Path;import subprocess,json,os;D=Path(%r);p=subprocess.Popen([%r,str(D/'queue_comparison.py')],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=(D/'comparison-queue.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);print(json.dumps(dict(pid=p.pid,root=str(D))))"%(D,'/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python')
    out=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
    (HERE/'FUSION_COMPARISON_QUEUE_DEPLOY.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out))
finally:s.close();c.close()
