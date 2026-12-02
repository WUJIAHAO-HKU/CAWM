from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
OLD='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v2-reprojection10px'
NEW=OLD.replace('v2-reprojection10px','v3-measurement-tolerance')
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 for tag in ['M0-H1-U10','M0-H1-U50']:
  proof=json.loads(s.open(NEW+'/RGB_HISTORY_'+tag+'_STATUS.json').read().decode())
  assert proof['phase']=='complete' and proof['frames']==55 and proof['invalid_frames']==[],proof
 code=r'''from pathlib import Path
import json,os,signal,time
old=Path(__OLD__);D=Path(__NEW__);state=json.loads((old/'EVALUATION_STATUS.json').read_text())
pid=state['pid'];q=Path('/proc')/str(pid)/'cmdline';owned=[]
if q.exists() and str(old/'fixed10_native_evaluation_owner_io_v2.py').encode() in q.read_bytes().split(bytes([0])):
 owned.append(dict(pid=pid,cmd=q.read_bytes().replace(bytes([0]),b' ').decode()));os.kill(pid,signal.SIGTERM)
record=dict(reason='Development observer profile superseded after causal RGB-history replay; independent final tests have not begun',
 previous_status=state,new_profile_root=str(D),old_actual_actions_and_private_records_preserved=True,
 interrupted_development_trial_is_not_a_complete_task_SR_result=True,owned_signalled_actors=owned,epoch=time.time())
(old/'SUPERSEDED_BY_MEASUREMENT_TOLERANCE.json').write_text(json.dumps(record,indent=2))
print(json.dumps(dict(old_owner=pid,new_root=str(D),last_actual_controls=state.get('current',{}).get('executed_controls'))))
'''.replace('__OLD__',repr(OLD)).replace('__NEW__',repr(NEW))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=20))
 source=(H/'fixed10_native_evaluation_owner.py').read_text(encoding='utf-8')
 source=source.replace('from collection_io_resilience import read_json,write_json','from evaluation_io_resilience_v2 import read_json,write_json',1)
 source=source.replace('signal.alarm(72*3600)','signal.alarm(7*24*3600)',1)
 source=source.replace("    priority=(0 if p['split']=='final_test' else 1,['M0','A2','A3','A1'].index(p['variant']),seed)",
 """    finished=sum((job/('seed'+str(s))/'PAIRED_ATTEMPT.json').exists() for s in p['episode_seeds'])
    minimum=int(job.name.rsplit('-U',1)[1]) if '-U' in job.name else 100
    priority=(0 if p['split']=='final_test' else 1,-p['trained_horizon'],-minimum,finished,['M0','A2','A3','A1'].index(p['variant']),seed)""",1)
 source=source.replace("   apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)",
 """   try:apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=15)
   except subprocess.TimeoutExpired:
    fcntl.flock(lease,fcntl.LOCK_UN);save(phase='waiting_GPU_query_recovery');time.sleep(5);continue""",1)
 compile(source,'v3-round-robin-evaluation-owner.py','exec')
 with s.open(NEW+'/fixed10_native_evaluation_owner_io_v3.py','w') as f:f.write(source)
 s.put(str(H/'evaluation_io_resilience_v2.py'),NEW+'/evaluation_io_resilience_v2.py')
 code=r'''from pathlib import Path
import json,subprocess,time
D=Path(__ROOT__);P=Path('/opt/data/private/qawm_assembly');assert not (D/'EVALUATION_DEPLOY.json').exists()
command='\n'.join(['cd '+str(P),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
 'export LD_LIBRARY_PATH="'+str(P)+'/Mini/training/graphics:$LD_LIBRARY_PATH"',
 'export PYTHONPATH="'+str(P)+':'+str(P)+'/Mini:'+str(P)+'/src"',
 'export QAWM_NATIVE_PYTHON="'+str(P)+'/envs/isaac-glibc235/bin/python"',
 'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES','export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1',
 'exec "'+str(P)+'/envs/isaac-glibc235/bin/python" -u "'+str(D/'fixed10_native_evaluation_owner_io_v3.py')+'"'])
p=subprocess.Popen(['bash','-lc',command],stdout=(D/'evaluation-owner-v3.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,root=str(D),estimated_pose_tolerance_m=10e-6,pixel_tolerance=10.,
 full_architecture_all_physics_constraints_and_same10_data_retained=True,
 preferred_development_checkpoints='Newest trained horizon, completed100-stage or newer progress snapshot first',
 final32_seeds_per_model='Paired round-robin once actual100/100/100 weights are frozen',
 public_history_checks='Both old10-update and newer69-update M0 have55/55 usable real observed frames after admission correction',epoch=time.time())
(D/'EVALUATION_DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
doc=P/'Mini/doc/fixed10_contact_execution_v3_20261102.json';doc.write_text(json.dumps(v,indent=2))
with (P/'Mini/doc/past_experiment.md').open('a') as f:f.write('\n\n### 2026-11-02: Contact-phase observer admission and early multi-step training\n\nThe54-control M0-U10 development failure was traced to the RGB pose/CAD rejection margin0.1um, not low image visibility: frames51-54 had high visual visibility but estimated finger overlap2.12-8.19um. On the same real55-frame public history, the69-update checkpoint also lost observations for0.12-2.37um estimated support overlap. A new common10um estimated-pose tolerance retains measured stereo10px checks, all learned modules and the complete final physical solver; native success/penetration metrics are unchanged. Both M0 histories now replay55/55 usable frames, without extending confidence lifetime, simulator truth inputs or forced fresh flags. Earlier development runs and interrupted raw actions are retained under previous profiles. The new SDK owner starts real closed-loop evaluation with fresher weights and paired scheduling. Training is resequenced identically for all variants asH1x100,H5x10,H10x10,H5to100,H10to100, retaining optimizer state, same10episodes, B4 and every original full-horizon loss; actual final totals remain100 per horizon. Early multi-step checkpoints are development only. No full-task success is claimed by the replay.\n')
'''.replace('__ROOT__',repr(NEW))
 v=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=20));(H/'FIXED10_V3_EXECUTION_DEPLOY.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:s.close();c.close()
for name in ['relay_fixed10_trained_checkpoints.py','fixed10_status.py','fixed10_native_live.py','fixed10_direct_progress.py','fixed10_compact_status.py']:
 p=H/name;text=p.read_text(encoding='utf-8');assert OLD in text;p.write_text(text.replace(OLD,NEW),encoding='utf-8')
import shutil
for name in ['FIXED10_ACTUAL_PAIRED_RESULTS.json','FIXED10_DIRECT_PROGRESS.json']:
 p=H/name
 if p.exists():shutil.copy2(p,H/('V2_ARCHIVED_'+name))
