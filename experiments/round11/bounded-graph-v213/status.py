from pathlib import Path
import sys,json,shlex
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from transfer_public_targets import connection
from transfer_completed_native import execute
N='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance/bounded-graph-v213'
code="""from pathlib import Path
import json
D=Path(%r);S=D.parent
def read(p):return json.loads(p.read_text()) if p.exists() else None
v=read(S/'EVALUATION_STATUS.json');g={k:v.get(k) for k in ['phase','job','seed','worker_pid','current']}
r={'state':read(D/'STATUS.json'),'prepared':read(D/'PREPARED.json'),'comparison':read(D/'COMPARISON.json'),'evaluation':g}
for p in D.glob('*.log'):r[p.name]=p.read_text()[-1300:]
p=D/'memory.jsonl'
if p.exists():
 samples=[json.loads(x) for x in p.read_text().splitlines()]
 r['peak_device_MiB']=max(int(x['gpu_MiB'].split(',')[0]) for x in samples)
 r['peak_host_GiB']=round(max(x['host_bytes'] for x in samples)/2**30,2)
 r['observed_failcnt_range']=[min(x['host_failcnt'] for x in samples),max(x['host_failcnt'] for x in samples)]
print(json.dumps(r))"""%N
c=connection('219.223.181.7',25118)
try:raw=execute(c,'python3 -c '+shlex.quote(code),timeout=25)
finally:c.close()
(D/'LIVE.json').write_text(raw,encoding='utf-8')
print(raw)
