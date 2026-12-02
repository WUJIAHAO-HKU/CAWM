from pathlib import Path
import shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118)
try:
 code=r'''from pathlib import Path
import os,subprocess,json,signal
G=Path(__G__);P=Path('/opt/data/private/qawm_assembly')
text=(G/'grasp_repair_v10_fixture_check.py').read_text().replace('GRASP_REPAIR_V10','GRASP_REPAIR_V11')
anchor='    physics=model.physics'
assert text.count(anchor)==1
text=text.replace(anchor,anchor+'\n    physics.compile_geometry=False;physics._geometry_core=None')
p=G/'grasp_repair_v11_fixture_check.py';p.write_text(text)
prior=G/'GRASP_REPAIR_V10_STATUS.json'
if prior.exists():
 state=json.loads(prior.read_text());pid=state['pid'];cmd=Path('/proc')/str(pid)/'cmdline'
 if state['phase'] not in ['complete','failed'] and cmd.exists() and b'grasp_repair_v10_fixture_check.py' in cmd.read_bytes():
  (G/'V10_CPU_COMPILER_REPLACED.json').write_text(json.dumps(dict(reason='Untimed CPU audit must use actual tensor geometry; disable accidental repeated torch.compile specializations',old_status=state)))
  os.kill(pid,signal.SIGTERM)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(P)+':'+str(P/'Mini')+':'+str(P/'src'))
proc=subprocess.Popen(['timeout','--signal=TERM','900',str(P/'envs/isaac-glibc235/bin/python'),'-u',str(p)],env=env,cwd=str(P),
 stdout=(G/'grasp-repair-v11.log').open('wb'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=proc.pid,scope='Raw tensor CPU reference of full repaired predictor; all physical equations retained')))
'''.replace('__G__',repr(G))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
finally:c.close()
