from pathlib import Path
import shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 s.put(str(H/'contact_limited_actuator_v17.py'),G+'/contact_limited_actuator_v17.py')
 code=r'''from pathlib import Path
import os,subprocess,json,shutil,hashlib
G=Path(__G__);P=Path('/opt/data/private/qawm_assembly');prior=G/'source-v14-0deed8b20a0a'
source=G/'source-v17-contact-limited';assert not source.exists();shutil.copytree(prior,source)
shutil.copy2(G/'contact_limited_actuator_v17.py',source/'contact_limited_actuator_v17.py')
manifest=json.loads((source/'source-manifest.json').read_text());manifest['files']['contact_limited_actuator_v17.py']=hashlib.sha256((source/'contact_limited_actuator_v17.py').read_bytes()).hexdigest()
(source/'source-manifest.json').write_text(json.dumps(manifest,indent=2))
text=(G/'grasp_repair_v15_fixture_check.py').read_text().replace('GRASP_REPAIR_V15','GRASP_REPAIR_V17')
anchor='    physics.step=MethodType(physics._adaptive_numerical_reference_step,physics)'
text=text.replace(anchor,"    from contact_limited_actuator_v17 import install as contact_travel\n    report['repairs']['contact_travel']=contact_travel(physics)\n"+anchor)
p=G/'grasp_repair_v17_fixture_check.py';p.write_text(text)
bootstrap='import sys,runpy;sys.path.insert(0,'+repr(str(source))+');runpy.run_path('+repr(str(p))+',run_name="__main__")'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(P)+':'+str(P/'Mini')+':'+str(P/'src'))
proc=subprocess.Popen(['timeout','--signal=TERM','600',str(P/'envs/isaac-glibc235/bin/python'),'-u','-c',bootstrap],env=env,cwd=str(P),
 stdout=(G/'grasp-repair-v17.log').open('wb'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=proc.pid,frozen_source=str(source),scope='Unilateral motor travel + full contact/residual model')))
'''.replace('__G__',repr(G))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
finally:s.close();c.close()
