from pathlib import Path
import json,shlex,subprocess,sys,time
from transfer_public_targets import connection
from transfer_completed_native import execute
L=Path(__file__).resolve().parent
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance';F=S+'/public-stop-recorded-v128'
PY='/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python'
source=(L/'render_model_visualization_v128.py').read_text(encoding='utf-8')
source=source.replace("('WRIST RGB | local contact','FIXED RGB | global workspace')","('FIXED RGB | global workspace','WRIST RGB | local contact')")
source=source.replace("out=root/'visualization'","out=root/'visualization-v129'")
source=source.replace("receipt=dict(schema='qawm-actual-RGB-model-overlay-v128',","receipt=dict(schema='qawm-actual-RGB-model-overlay-v129',renderer_version=129,sensor_view_order=['fixed_detail','wrist'],")
compile(source,'render_model_visualization_v129.py','exec');(L/'render_model_visualization_v129.py').write_text(source,encoding='utf-8')
c=connection('219.223.181.7',25118)
try:
 s=c.open_sftp()
 for name in ['render_model_visualization_v129.py','coordinate_verified_videos_v129.py']:s.put(str(L/name),F+'/'+name)
 code='''from pathlib import Path
import json,subprocess,time
F=Path(%r);PY=%r
if (F/'VIDEO_COORDINATOR_START_V129.json').exists():
 print((F/'VIDEO_COORDINATOR_START_V129.json').read_text());raise SystemExit(0)
p=subprocess.Popen([PY,'-u',str(F/'coordinate_verified_videos_v129.py')],stdout=(F/'video-coordinator-v129.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,epoch=time.time(),formal_evaluation_untouched=True,actual_sensor_view_order=['fixed_detail','wrist']);(F/'VIDEO_COORDINATOR_START_V129.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''%(F,PY)
 result=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
 (L/'VIDEO_COORDINATOR_START_V129.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(result)
finally:c.close()
# A separate local delivery worker uses the corrected renderer only. Stop the
# previous owned CPU delivery process after inspecting its exact command line.
old=json.loads((L/'VIDEO_DELIVERY_START_V128.json').read_text(encoding='utf-8'))
command="$taskProcess=Get-CimInstance Win32_Process -Filter 'ProcessId = %d'; if ($taskProcess) { if ($taskProcess.CommandLine -notlike '*relay_success_videos_v128.py*') { throw 'PID identity changed' }; Stop-Process -Id %d -ErrorAction Stop }"%(old['pid'],old['pid'])
subprocess.run(['powershell','-NoProfile','-Command',command],check=True,timeout=20)
with (L/'video-delivery-v128.log').open('ab') as log:
 p=subprocess.Popen([sys.executable,'-u',str(L/'relay_success_videos_v128.py')],stdout=log,stderr=subprocess.STDOUT,cwd=str(L),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
(L/'VIDEO_DELIVERY_START_V129.json').write_text(json.dumps(dict(pid=p.pid,epoch=time.time(),renderer=129),indent=2),encoding='utf-8');print('delivery_pid',p.pid)
