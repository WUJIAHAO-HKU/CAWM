from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
c=connection('10.103.9.37',50791)
try:
 code=r'''from pathlib import Path
import json,subprocess,os,time
D=Path('/opt/qawm-contact/round11/full-task-fixed10-matched-v1')
v=json.loads((D/'DATA_PREPARATION_STATUS.json').read_text())
if v.get('phase')=='failed' and "full_native_condition_sha256" in v.get('error',''):
 p=subprocess.Popen(['/opt/qawm-contact/envs/train/bin/python','-u',str(D/'build_fixed10_training_data.py')],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=(D/'data-preparation.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
 v=dict(restarted_after_missing_snapshot_metadata=True,pid=p.pid,actual_data_changed=False,epoch=time.time())
print(json.dumps(v))
print(json.dumps({p.name:json.loads(p.read_text()) for p in D.glob('OWNER_GPU*.json')}))
'''
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=20))
finally:c.close()
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
 for a,b in [('M0-H5-success-priority-native-v1/package/run_diagnostic_native.py','fixed10-native-runner.py'),
  ('full-task-60substep-cohort-v3-io-recovery/worker0/run_rgb_full_task_collection.py','fixed10-collection-runner.py'),
  ('M0-H5-success-priority-native-v1/package/visual_observability_mppi.py','fixed10-visual-observability.py'),
  ('M0-H5-success-priority-native-v1/package/feasibility_restart_mppi.py','fixed10-feasibility-restart.py')]:s.get(R+'/'+a,str(H/b))
 code=r'''from pathlib import Path
import json,subprocess
R=Path(ROOT);D=R/'full-task-60substep-cohort-v3-io-recovery'
print(json.dumps(dict(collector=json.loads((D/'STATUS.json').read_text()),gpu_apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader'],text=True))))'''.replace('Path(ROOT)','Path('+repr(R)+')')
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=20))
finally:s.close();c.close()
