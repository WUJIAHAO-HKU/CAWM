from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent;c=connection('10.103.9.37',50791)
try:
 code=r'''from pathlib import Path
import json
D=Path('/opt/qawm-contact/round11/full-task-fixed10-matched-v1')
out={}
for v in ['M0','A2']:
 out[v]={}
 for stage in ['H1','H5','H10']:
  p=D/'runs'/v/stage/'training.jsonl'
  rows=[json.loads(x) for x in p.read_text().splitlines()]
  row=next((r for r in reversed(rows) if r.get('optimizer_committed')),None)
  if row is None:continue
  out[v][stage]=dict(keys=list(row),loss_terms=row.get('stats',{}).get('terms'),
    gradient_records={k:x for k,x in row.items() if 'grad' in k or 'evidence' in k})
print(json.dumps(out))
'''
 v=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
 (H/'GRASP_GRADIENT_SCALE_V2.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:c.close()
