from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
L=Path(__file__).resolve().parent
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
code=r'''
from pathlib import Path
import json,time,subprocess
S=Path(__S__);p=S/'jobs/M0-public-stop-recorded-v128-development-H10';t=p/'seed2026112101'
plan=json.loads((p/'plan.json').read_text());rows=[json.loads(l) for l in (t/'public-policy-calls.jsonl').read_text().splitlines()]
last=rows[-1]['record'];planner=last['planner']
monitor=[json.loads(l) for l in (t/'public-completion-monitor.jsonl').read_text().splitlines()]
out={'epoch':time.time(),'status':json.loads((t/'status.json').read_text()),'monitor':monitor[-1],
 'fusion':planner.get('qualified_original_tensor_fusion'),'physics':planner.get('physics_optimization'),
 'planner_keys':list(planner),'last_timing':last.get('timing'),
 'source_bindings':{k:v for k,v in plan.items() if isinstance(v,dict) and 'path' in v},
 'planning_receipts':[{k:r['record']['planner'].get(k) for k in ['horizon','candidates','iterations_count','outcome','exact_invalid_prefix_pruning','adaptive_integration','feasibility_backtracking','feasibility_restart']} for r in rows[-3:]],
 'GPU':subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.used,utilization.gpu','--format=csv,noheader'],text=True)}
print(json.dumps(out))
'''.replace('__S__',repr(S))
c=connection('219.223.181.7',25118)
try:
 d=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
 (L/'BOTTLENECK_LIVE_V135.json').write_text(json.dumps(d,indent=2),encoding='utf-8')
 print(json.dumps({k:v for k,v in d.items() if k not in ['source_bindings','physics']},indent=2))
 s=c.open_sftp();out=L/'profiling-source-v135';out.mkdir(exist_ok=True)
 package=d['source_bindings']['package']['path']
 for name in s.listdir(package):
  if name.endswith('.py'):s.get(package+'/'+name,str(out/name))
 for key in ['runtime','framework','model_source']:
  r=d['source_bindings'][key]['path'];dest=out/key;dest.mkdir(exist_ok=True)
  for name in s.listdir(r):
   if name.endswith('.py') or name.endswith('.json'):s.get(r+'/'+name,str(dest/name))
 print('Source snapshot fetched')
finally:c.close()
