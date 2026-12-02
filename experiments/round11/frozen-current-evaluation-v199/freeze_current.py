"""Finish the live owned transaction, retire training, freeze the actual M0."""
from pathlib import Path
import hashlib,json,os,signal,shutil,time
D=Path(__file__).resolve().parent;F=D.parent/'rigid-position600-v182'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def proc(pid):
 try:
  p=Path('/proc')/str(pid);s=(p/'stat').read_text().rsplit(')',1)[1].split()
  return dict(state=s[0],start=s[19],cmd=(p/'cmdline').read_text().replace('\0',' '))
 except FileNotFoundError:return None
def save(**v):
 p=D/'FREEZE_STATUS.json';q=p.with_suffix('.pending');q.write_text(json.dumps(dict(pid=os.getpid(),epoch=time.time(),**v),indent=2));q.replace(p)

def main():
 request=read(D/'USER_STOP_REQUEST.json');owner=request['supervisor'];op=proc(owner['pid'])
 assert op and op['state']=='T' and str(F/'owner.py') in op['cmd']
 worker=proc(owner['worker_pid']);identity=worker
 deadline=time.monotonic()+900
 while worker and worker['state']!='Z':
  assert worker['start']==identity['start']
  assert str(F/'launch.py') in worker['cmd']
  save(phase='waiting_final_owned_optimizer_transaction',worker_pid=owner['worker_pid'])
  if time.monotonic()>deadline:raise TimeoutError('Current bounded transaction did not finish')
  time.sleep(5);worker=proc(owner['worker_pid'])
 status=read(Path(owner['output'])/'status.json')
 assert status['phase'] in ['bounded_incomplete','complete']
 assert status['actual_optimizer_updates_this_block']>0
 # The worker committed and exited. Terminating its paused supervisor now
 # prevents every future variant dispatch without interrupting an update.
 os.kill(owner['pid'],signal.SIGTERM);os.kill(owner['pid'],signal.SIGCONT)
 end=time.monotonic()+30
 while proc(owner['pid']) and proc(owner['pid'])['state']!='Z' and time.monotonic()<end:time.sleep(.3)
 assert not proc(owner['pid']) or proc(owner['pid'])['state']=='Z'
 import torch
 torch.set_num_threads(1)
 cp=Path(owner['output'])/'checkpoint.pt';payload=torch.load(cp,map_location='cpu',weights_only=True)
 actual=payload['resume']['phase_updates'];assert actual==status['phase_updates']
 assert actual['H1']==200 and actual['H5']==200 and 100<=actual['H10']<=200 and actual['grounding']==0
 cfg=read(F/'PROTOCOL.json');parent=cfg['parents']['M0']
 for name,digest in read(F/'SOURCE_FILES.json').items():assert sha(F/name)==digest
 assert payload['rigid_position600_v182']['protocol_sha256']==sha(F/'PROTOCOL.json')
 assert payload['training_protocol']['variant_id']=='M0'
 assert payload['training_protocol']['dataset_manifest_sha256']==cfg['data']['manifests']['dataset']['sha256']
 admission=payload['rigid_position600_v182']['model_receipts'][-1]['position_solver']['admission']
 assert admission['position_source_sha256']==sha(F/'rotational_position.py')
 assert admission['support_source_sha256']==sha(F/'full_support_position.py')
 out=F/'exports/M0/USER_FROZEN_V199';out.mkdir(exist_ok=True)
 target=out/'checkpoint.pt'
 if target.exists():assert sha(target)==sha(cp)
 else:shutil.copy2(cp,target)
 receipt=dict(scope='user_frozen_current_M0_independent_test_v199',variant_id='M0',training_episodes=10,trained_horizon=10,
  snapshot_sha256=parent['snapshot_sha256'],checkpoint_sha256=sha(target),logical_parameters=parent['logical_parameters'],
  actual_phase_updates=actual,world_optimizer_steps=int(payload['state_dict']['world_optimizer_steps']),
  global_qualification_flags={k:bool(payload['state_dict'][k]) for k in ['scene_qualified','target_marker_qualified','orientation_qualified']},
  training_protocol_sha256=sha(F/'PROTOCOL.json'),position_solver=cfg['position_solver'],
  repaired_training_provenance=dict(actual_phase_updates=actual,same10_episodes=True,visual_auxiliary_updates_separate=48,
    pretraining_lineage=parent['pretraining_lineage'],original300_parent=parent['checkpoint'],
    numerical_training_protocol_sha256=sha(F/'PROTOCOL.json'),position_solver_admission=admission),
  final_all600=all(actual['H'+str(h)]==200 for h in [1,5,10]),
  user_stopped_training=True,selected_before_fresh_test=True,previous600_budget_not_claimed_complete=True,
  float_training_entry=payload['training_protocol']['full_source_sha256'])
 rp=out/'NATIVE_TRAINING_RECEIPT.json';rp.write_text(json.dumps(receipt,indent=2)+'\n')
 export=dict(checkpoint=dict(path=str(target),sha256=sha(target)),receipt=dict(path=str(rp),sha256=sha(rp)),
  actual_phase_updates=actual,actual_training_updates=sum(actual.values()),selected_by='Latest committed checkpoint at user stop request; no test outcomes inspected',
  training_owner_terminated=True,training_worker_exited=True,epoch=time.time())
 (out/'EXPORT.json').write_text(json.dumps(export,indent=2)+'\n')
 (F/'USER_PAUSED_FOR_CURRENT_EVALUATION_V199.json').write_text(json.dumps(export,indent=2)+'\n')
 save(phase='current_M0_frozen_training_stopped',export=export);print(json.dumps(export),flush=True)

if __name__=='__main__':
 try:main()
 except BaseException as error:save(phase='requires_repair',error=repr(error));raise
