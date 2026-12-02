from pathlib import Path
import shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 s.put(str(H/'synchronous_contact_integration_v21.py'),G+'/synchronous_contact_integration_v21.py')
 code=r'''from pathlib import Path
import os,subprocess,json,shutil,hashlib,signal
G=Path(__G__);P=Path('/opt/data/private/qawm_assembly');source=G/'source-v22-synchronous';assert not source.exists()
shutil.copytree(G/'source-v19-matched-skin',source);shutil.copy2(G/'synchronous_contact_integration_v21.py',source/'synchronous_contact_integration_v21.py')
manifest=json.loads((source/'source-manifest.json').read_text());manifest['files']['synchronous_contact_integration_v21.py']=hashlib.sha256((source/'synchronous_contact_integration_v21.py').read_bytes()).hexdigest()
(source/'source-manifest.json').write_text(json.dumps(manifest,indent=2))
text=(G/'validate_synchronous_grasp_v21.py').read_text().replace('SYNC_GRASP_V21','SYNC_GRASP_V22').replace('GRASP_REPAIR_ADMISSION_V21','GRASP_REPAIR_ADMISSION_V22')
p=G/'validate_synchronous_grasp_v22.py';p.write_text(text)
prior=G/'SYNC_GRASP_V21_STATUS.json'
if prior.exists():
 state=json.loads(prior.read_text());pid=state['pid'];cmd=Path('/proc')/str(pid)/'cmdline'
 if state['phase'] not in ['complete','failed'] and cmd.exists() and b'validate_synchronous_grasp_v21.py' in cmd.read_bytes():
  (G/'SYNC_V21_SUPERSEDED.json').write_text(json.dumps(dict(previous_status=state,reason='Restore predicted actuator velocity after start-pose projection; original start projection overwrites its velocity field')))
  os.kill(pid,signal.SIGTERM)
bootstrap='import sys,runpy;sys.path.insert(0,'+repr(str(source))+');runpy.run_path('+repr(str(p))+',run_name="__main__")'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(P)+':'+str(P/'Mini')+':'+str(P/'src'))
proc=subprocess.Popen(['timeout','--signal=TERM','1200',str(P/'envs/isaac-glibc235/bin/python'),'-u','-c',bootstrap],env=env,cwd=str(P),
 stdout=(G/'synchronous-grasp-v22.log').open('wb'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=proc.pid,frozen_source=str(source),scope='Time-consistent contact solve and predicted actuator velocities retained')))
'''.replace('__G__',repr(G))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
finally:s.close();c.close()
