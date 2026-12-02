from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent;G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 s.put(str(H/'watch_native_completion_v33.py'),G+'/watch_native_completion_v33.py')
 code=r'''from pathlib import Path
import os,json,subprocess
G=Path(GPATH);P=Path('/opt/data/private/qawm_assembly')
p=subprocess.Popen([str(P/'envs/isaac-glibc235/bin/python'),'-u',str(G/'watch_native_completion_v33.py')],
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
 cwd=str(P),stdout=(G/'passive-native-completion-v33.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=p.pid,scope='Read-only offline endpoint-condition monitoring; no policy or formal SR changes')))'''.replace('GPATH',repr(G))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
finally:s.close();c.close()
