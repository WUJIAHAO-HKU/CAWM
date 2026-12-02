"""Read compact, actual collection progress without changing resident workers."""
from pathlib import Path
import json, shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE = Path(__file__).resolve().parent
D = '/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/full-task-RGB-servo-cohort-v3'
c = connection('219.223.181.7', 25118)
try:
    code = r'''from pathlib import Path
import json,time
D=Path(ROOT)
read=lambda p:json.loads(p.read_text()) if p.exists() else None
root=read(D/'STATUS.json');progress=read(D/'DATASET_PROGRESS.json') or {}
out=dict(epoch=time.time(),owner_phase=(root or {}).get('phase'),
 actual_successful_training_episodes=progress.get('actual_successful_training_episodes',0),
 active_teacher=read(D/'ACTIVE_TEACHER.json'),pause=read(D/'PAUSE_BETWEEN_EPISODES.json'),workers=[])
for slot in [0,1]:
 w=D/('worker'+str(slot));status=read(w/'STATUS.json') or {};seed=status.get('current_episode')
 trace=w/'episodes'/str(seed)/'teacher-trace.jsonl'
 lines=trace.read_text().splitlines() if trace.exists() else []
 records=[json.loads(s) for s in lines]
 changes=[]
 for i,r in enumerate(records):
  if i==0 or r['teacher_stage']!=records[i-1]['teacher_stage']:
   changes.append(dict(control=i,stage=r['teacher_stage'],estimated_z_um=r['estimated_object_position_m'][2]*1e6))
 results=[read(p) for p in sorted((w/'episodes').glob('*/RESULT.json'))]
 out['workers'].append(dict(slot=slot,status=status,last_trace=records[-1] if records else None,
  stage_changes=changes,recent_results=[{k:r.get(k) for k in ['episode_id','split','success','actual_controls','error','endpoint','started_epoch','ended_epoch']} for r in results[-3:]]))
print(json.dumps(out))
'''.replace('ROOT', repr(D))
    result = json.loads(execute(c, 'python3 -c ' + shlex.quote(code), timeout=30))
    (HERE / 'FULL_TASK_DATA_LIVE_PROGRESS.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))
finally:
    c.close()
