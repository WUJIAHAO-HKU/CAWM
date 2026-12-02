"""Passive offline prefix diagnostics. Never modifies policy, physics or SR."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
from dataclasses import replace
import json,time,hashlib,importlib.util,traceback
import numpy as np
G=Path(__file__).resolve().parent;S=G.parent/'fixed10-matched-evaluation-v3-measurement-tolerance'
P=Path('/opt/data/private/qawm_assembly');cache={};observed={};deadline=time.time()+7*86400
def read(p):return json.loads(Path(p).read_text())
def save(p,v):
 p=Path(p);q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2));q.replace(p)
while time.time()<deadline:
 try:
  owner=read(S/'EVALUATION_STATUS.json');name=owner.get('job');seed=owner.get('seed')
  if not name or seed is None:time.sleep(15);continue
  job=S/'jobs'/name;plan=read(job/'plan.json');E=job/('seed'+str(seed));N=E/'native'/str(seed)
  key=name+'-'+str(seed)
  if key not in cache:
   path=Path(plan['endpoint_evaluator']['path'])
   assert hashlib.sha256(path.read_bytes()).hexdigest()==plan['endpoint_evaluator']['sha256']
   spec=importlib.util.spec_from_file_location('passive_endpoint_'+str(len(cache)),path);module=importlib.util.module_from_spec(spec)
   __import__('sys').modules[spec.name]=module;spec.loader.exec_module(module)
   initial=read(N/'private-initial-diagnostic.json');config=read(Path(plan['runtime']['path'])/'full-condition.json')['settings']['declared_config']
   target_offset=np.asarray(config['target_offset_m'],float)
   # Frozen scene places the support at the midpoint of source and target.
   # This is evaluation geometry only, separate from the policy goal estimate.
   goal=np.asarray(initial['support']['center_m'],float)+target_offset/2
   goal[2]=initial['object_position_m'][2]
   cache[key]=dict(module=module,rows=[],last=0,source=initial['object_position_m'],goal=goal.tolist(),
    cube_half_side_m=initial['object_size_m'][0]/2,protocol=module.CubeEndpointProtocol(**plan['endpoint_protocol']))
  item=cache[key]
  while True:
   p=N/('private-control-'+str(item['last']+1).zfill(3)+'.json')
   if not p.exists():break
   item['rows'].append(read(p));item['last']+=1
  rows=item['rows'];n=len(rows)
  if n>=item['protocol'].stable_steps:
   result=item['module'].evaluate_cube_episode(rows,goal_center_m=item['goal'],source_center_m=item['source'],
     cube_half_side_m=item['cube_half_side_m'],protocol=replace(item['protocol'],decisions=n))
   record=dict(schema='qawm-passive-observed-prefix-v33',pid=os.getpid(),job=name,seed=seed,observed_controls=n,
     prefix_satisfies_same_endpoint_conditions=bool(result['success']),diagnostic_result=result,
     formal_fixed_horizon=item['protocol'].decisions,formal_task_SR=None,
     policy_actions_or_episode_termination_changed=False,private_diagnostics_read_offline_only=True,
     evaluator_binding=plan['endpoint_evaluator'],checkpoint=plan['checkpoint'],epoch=time.time())
   save(G/'PASSIVE_NATIVE_COMPLETION_V33.json',record)
   if result['success'] and key not in observed:
    observed[key]=record;save(G/'OBSERVED_TASK_COMPLETIONS_V33.json',dict(records=list(observed.values()),formal_SR=None))
    save(P/'Mini/doc'/('observed_task_completion_'+name+'_'+str(seed)+'.json'),record)
  time.sleep(15)
 except Exception as e:
  save(G/'PASSIVE_NATIVE_COMPLETION_V33.json',dict(phase='retry',pid=os.getpid(),error=repr(e),traceback=traceback.format_exc(),epoch=time.time(),formal_SR=None))
  time.sleep(15)
