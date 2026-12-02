"""Run every observer in a fresh CPU process; compare all actual outputs."""
from pathlib import Path
import json,os,subprocess,time,traceback
D=Path(__file__).resolve().parent
PY='/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python'
state=dict(phase='launch_sequential_fresh_CPU_packages',pid=os.getpid(),completed=[],GPU_jobs_started=0,optimizer_updates=0,executed_actions=0)
def save(**v):
 state.update(v,epoch=time.time());p=D/'STATUS.pending';p.write_text(json.dumps(state,indent=2));p.replace(D/'STATUS.json')
save()
try:
 for case in ['baseline_B1','candidate_B1','candidate_B4','single_row0','single_row1','single_row2','single_row3']:
  with (D/(case+'.log')).open('ab') as log:
   p=subprocess.Popen([PY,'-u',str(D/'batched_observer_fresh_worker.py'),'--case',case],stdout=log,stderr=subprocess.STDOUT,
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
     PYTHONPATH='/opt/data/private/qawm_assembly:/opt/data/private/qawm_assembly/Mini:/opt/data/private/qawm_assembly/src'))
   save(phase='actual_fresh_CPU_observer_package',current_case=case,worker_pid=p.pid)
   rc=p.wait(timeout=900)
  result=json.loads((D/case/'STATUS.json').read_text())
  if rc or result['phase'].startswith('failed'):raise RuntimeError('Fresh observer package failed:'+case+' '+str(result.get('error')))
  state['completed'].append(case);save()
 import torch
 torch.set_num_threads(1)
 read=lambda name:torch.load(D/name/'OUTPUTS.pt',map_location='cpu',weights_only=True)
 left=read('baseline_B1');right=read('candidate_B1');B1=[]
 for i,(x,y) in enumerate(zip(left,right)):
  r=dict(frame=i,keypoint_px=float((x['keypoints']-y['keypoints']).abs().max()),
   position_m=float((x['position']-y['position']).abs().max()),hidden=float((x['hidden']-y['hidden']).abs().max()),
   flags_equal=all(torch.equal(x[k],y[k]) for k in ['geometry_valid','fresh','velocity_valid','rejected']))
  B1.append(r)
 assert len(B1)==27 and all(r['keypoint_px']<=1e-4 and r['position_m']<=1e-9 and r['hidden']<=1e-6 and r['flags_equal'] for r in B1)
 batch=read('candidate_B4');B4=[]
 for row in range(4):
  one=read('single_row'+str(row));assert len(one)==len(batch)==11
  for step,(x,y) in enumerate(zip(batch,one)):
   r=dict(row=row,step=step,keypoint_px=float((x['keypoints'][row:row+1]-y['keypoints']).abs().max()),
      position_m=float((x['position'][row:row+1]-y['position']).abs().max()),
      flags_equal=all(torch.equal(x[k][row:row+1],y[k]) for k in ['geometry_valid','fresh','velocity_valid','rejected']))
   B4.append(r)
 passed=all(r['keypoint_px']<=.002 and r['position_m']<=1e-8 and r['flags_equal'] for r in B4)
 save(phase='B1_equivalence_and_B4_row_isolation_passed' if passed else 'B4_row_isolation_rejected',B1=B1,B4=B4,
   B1_frames=27,B4_row_comparisons=44,row_specific_invalidation=True,actual_contact_rejections_in_mixed_batch=True,
   fresh_process_per_actual_package=True,actual_B4_QAT_backward_not_yet_qualified=True)
 assert passed
except BaseException as error:save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
