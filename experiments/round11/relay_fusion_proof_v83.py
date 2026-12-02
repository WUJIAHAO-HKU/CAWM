"""Relay completed evidence only; never promote a partial speed/accuracy claim."""
from pathlib import Path
import hashlib,json,os,time,traceback
from transfer_public_targets import connection,read
from controller_status_io_v72 import atomic_json

HERE=Path(__file__).resolve().parent
A='/opt/qawm-contact/round11/fused-tiny-QP-qualification-v81'
D='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance/fused-tiny-QP-native-v83'
def save(**v):atomic_json(HERE/'FUSION_PROOF_RELAY_V83.json',dict(v,pid=os.getpid(),epoch=time.time()))
def cycle():
 a=connection('10.103.9.37',50791);sa=a.open_sftp()
 try:
  with sa.open(A+'/STATUS.json','rb') as f:data=f.read()
  proof=json.loads(data)
 finally:sa.close();a.close()
 if proof['phase']=='requires_repair':
  save(phase='A100_numerical_candidate_requires_repair',error=proof.get('error'));return True
 if proof['phase']!='complete':
  save(phase='waiting_complete_A100_proof',actual_phase=proof['phase'],completed_cases=len(proof.get('rows',[])));return False
 assert len(proof['rows'])==10 and proof['NN_weights_unchanged']
 if not all(r['all_forward_tensors_bitwise_equal'] for r in proof['rows']):
  save(phase='not_promoted_complete_outputs_not_bitwise_equal',rows=proof['rows']);return True
 left=[r['seconds'] for r in proof['steady'] if r['executor']=='reference'];right=[r['seconds'] for r in proof['steady'] if r['executor']=='fused']
 assert len(left)==len(right)==3
 record=dict(sha256=hashlib.sha256(data).hexdigest(),source_sha256=proof['source_sha256'],steady_speedup=(sum(left)/sum(right)),
  paired_steady_ratios=[x/y for x,y in zip(left,right)],source=A,epoch=time.time(),publication_latency_claimed=False)
 n=connection('219.223.181.7',25118);sn=n.open_sftp()
 try:
  for name,payload in [('A100_STATUS_PROOF.json',data),('A100_PROOF_COMPLETE.json',(json.dumps(record,indent=2)+'\n').encode())]:
   with sn.open(D+'/'+name+'.pending','wb') as f:f.write(payload)
   sn.posix_rename(D+'/'+name+'.pending',D+'/'+name)
 finally:sn.close();n.close()
 save(phase='complete_bitwise_proof_relayed_native_qualification_may_queue',proof=record,native_deployed=False);return True
if __name__=='__main__':
 deadline=time.time()+7*86400
 while time.time()<deadline:
  try:
   if cycle():break
  except Exception as e:save(phase='retry',error=repr(e),traceback=traceback.format_exc())
  time.sleep(30)
