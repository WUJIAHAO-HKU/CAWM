"""CPU-only public-history audit; never changes actions, budgets or termination."""
from pathlib import Path
import json,os,time,traceback
import torch
torch.set_num_threads(1)
F=Path(__file__).parent;S=F.parent
J=S/'jobs/M0-transport-contactgate-v142-development-H10'
def read(p):
 try:return json.loads(p.read_text())
 except (FileNotFoundError,json.JSONDecodeError):return None
def lines(p):
 if not p.exists():return []
 result=[]
 with p.open() as f:
  for line in f:
   try:result.append(json.loads(line))
   except json.JSONDecodeError:pass
 return result
def cycle():
 out=dict(pid=os.getpid(),epoch=time.time(),CPU_only=True,policy_modified=False,episodes=[],formal_SR=None)
 for seed in [2026112101,2026112102]:
  E=J/('seed'+str(seed));status=read(E/'status.json')
  if not status:continue
  calls=lines(E/'public-policy-calls.jsonl');times=[]
  for call in calls:
   t=call.get('record',{}).get('timing',{})
   if not t.get('first_in_episode') and t.get('planning_ms') is not None:times.append(t['planning_ms']/1000)
  row=dict(seed=seed,status=status,actual_committed_policy_calls=len(calls),
   steady_planning_s=times[-10:],mean_steady_planning_s=sum(times)/len(times) if times else None)
  public=lines(E/'public-completion-monitor.jsonl')
  if public:row['latest_public_completion']=public[-1]
  files=sorted((E/'model-visualization').glob('model-*.pt'))
  if len(files)>=2:
   before=torch.load(files[-2],map_location='cpu',weights_only=True)
   after=torch.load(files[-1],map_location='cpu',weights_only=True)
   physical=before.get('belief',{}).get('physical',{})
   following=after.get('belief',{}).get('physical',{})
   record=(before.get('planner_record') or {}).get('planner',{})
   sequence=record.get('returned_sequence')
   if physical and following and sequence:
    target=torch.tensor(sequence)
    matching=[p for p in before.get('rollouts',[]) if p['actions'].shape==(1,)+target.shape and torch.allclose(p['actions'][0],target,atol=1e-7,rtol=0)]
    if matching:
     prediction=matching[-1];old=physical['object_position_m'][0];actual=following['object_position_m'][0];imagined=prediction['object_position_m'][0,0]
     row['latest_public_prediction_check']=dict(control=before['control'],action=record.get('first_action'),
      predicted_delta_um=((imagined-old)*1e6).tolist(),observed_delta_um=((actual-old)*1e6).tolist(),
      prediction_error_um=float((imagined-actual).norm()*1e6),
      suspected_loss=bool(imagined[2]>old[2] and actual[2]<old[2]-10e-6),
      contact_belief=physical['contact_probability'][0].tolist(),
      next_contact_belief=following['contact_probability'][0].tolist(),
      hidden_simulator_state_used=False,diagnostic_only=True)
  out['episodes'].append(row)
 out['publisher']=read(F/'PUBLISHER_STATUS.json')
 return out
if __name__=='__main__':
 deadline=time.time()+7*86400
 while time.time()<deadline:
  try:out=cycle()
  except Exception as e:out=dict(pid=os.getpid(),epoch=time.time(),phase='audit_requires_repair',error=repr(e),traceback=traceback.format_exc(),policy_modified=False)
  q=F/'LIVE_TRANSPORT.pending';q.write_text(json.dumps(out,indent=2));q.replace(F/'LIVE_TRANSPORT.json')
  time.sleep(20)
