from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
L=Path(__file__).resolve().parent
F='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance/public-stop-recorded-v128'
PY='/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python'
c=connection('219.223.181.7',25118)
try:
 s=c.open_sftp()
 try:s.mkdir(F)
 except IOError:pass
 for name in ['activate_recorded_public_stop_v128.py','record_model_visualization_v128.py','render_model_visualization_v128.py']:
  compile((L/name).read_text(encoding='utf-8'),name,'exec');s.put(str(L/name),F+'/'+name)
 code='''from pathlib import Path
import subprocess,json,time
F=Path(%r);PY=%r
p=subprocess.Popen([PY,'-u',str(F/'activate_recorded_public_stop_v128.py')],stdout=(F/'activation.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=p.pid,epoch=time.time(),path=str(F))))
'''%(F,PY)
 result=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
 (L/'RECORDED_PUBLIC_STOP_ACTIVATION_V128.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(result)
finally:c.close()
