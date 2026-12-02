from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent;c=connection('219.223.181.7',25118)
try:
 code=r'''from pathlib import Path
import json,time
D=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
read=lambda p:json.loads(Path(p).read_text())
owner=read(D/'EVALUATION_STATUS.json');result={k:v for k,v in owner.items() if k not in ['results','current']}
result['current']=owner.get('current');result['live_epoch']=time.time()
job=D/'jobs'/owner.get('job','')
if job.is_dir():
 logs=list(job.glob('native-*.log'))
 if logs:
  p=max(logs,key=lambda p:p.stat().st_mtime)
  with p.open('rb') as f:f.seek(max(0,p.stat().st_size-3000));result['native_log_tail']=f.read().decode(errors='replace')
result['blocked_jobs']={p.parent.name:read(p) for p in (D/'jobs').glob('*/ENGINEERING_REPAIR_REQUIRED.json')}
result['results']=read(D/'PAIRED_RESULTS.json')
print(json.dumps(result))'''
 v=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=20));(H/'FIXED10_NATIVE_LIVE_CHECK.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:c.close()
