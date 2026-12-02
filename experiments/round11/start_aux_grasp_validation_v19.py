from pathlib import Path
import shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 for name in ['matched_contact_activation_v19.py','validate_aux_grasp_repair_v19.py']:s.put(str(H/name),G+'/'+name)
 code=r'''from pathlib import Path
import os,subprocess,json,shutil,hashlib
G=Path(__G__);P=Path('/opt/data/private/qawm_assembly');source=G/'source-v19-matched-skin';assert not source.exists()
shutil.copytree(G/'source-v17-contact-limited',source);shutil.copy2(G/'matched_contact_activation_v19.py',source/'matched_contact_activation_v19.py')
manifest=json.loads((source/'source-manifest.json').read_text());manifest['files']['matched_contact_activation_v19.py']=hashlib.sha256((source/'matched_contact_activation_v19.py').read_bytes()).hexdigest()
(source/'source-manifest.json').write_text(json.dumps(manifest,indent=2))
bootstrap='import sys,runpy;sys.path.insert(0,'+repr(str(source))+');runpy.run_path('+repr(str(G/'validate_aux_grasp_repair_v19.py'))+',run_name="__main__")'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(P)+':'+str(P/'Mini')+':'+str(P/'src'))
p=subprocess.Popen(['timeout','--signal=TERM','1800',str(P/'envs/isaac-glibc235/bin/python'),'-u','-c',bootstrap],env=env,cwd=str(P),
 stdout=(G/'aux-grasp-v19.log').open('wb'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=p.pid,frozen_source=str(source),scope='Learned RGB auxiliary candidate, full corrected contact model; no fitted pose is fed')))
'''.replace('__G__',repr(G))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
finally:s.close();c.close()
