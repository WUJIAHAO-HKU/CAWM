from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent;c=connection('219.223.181.7',25118)
try:
 code=r'''from pathlib import Path
import json,gzip,time
D=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v1')
rows=[]
for p in (D/'jobs').glob('*/seed*/attempt.json.gz'):
 with gzip.open(p,'rt') as f:r=json.load(f)
 rows.append(dict(job=p.parent.parent.name,seed=p.parent.name,
  **{k:r.get(k) for k in ['success','outcome','executed_controls','error','failure_record','failed_policy_timing','sensor_audits']}))
v=dict(epoch=time.time(),failures=rows)
print(json.dumps(v))'''
 v=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=25))
 (H/'FIXED10_FIRST_CLOSED_LOOP_FAILURES.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:c.close()
