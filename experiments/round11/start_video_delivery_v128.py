from pathlib import Path
import json,os,shlex,subprocess,sys,time
from transfer_public_targets import connection
from transfer_completed_native import execute
L=Path(__file__).resolve().parent
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
F=S+'/public-stop-recorded-v128';P=S+'/package-public-stop-recorded-v128';PY='/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python'
c=connection('219.223.181.7',25118)
try:
 s=c.open_sftp();s.put(str(L/'check_visualization_recording_v128.py'),F+'/check_visualization_recording_v128.py')
 code='import sys;sys.path.insert(0,%r);exec(compile(open(%r).read(),%r,"exec"),{"__file__":%r,"__name__":"__main__"})'%(P,F+'/check_visualization_recording_v128.py',F+'/check_visualization_recording_v128.py',F+'/check_visualization_recording_v128.py')
 print(execute(c,'env CUDA_VISIBLE_DEVICES= '+shlex.quote(PY)+' -c '+shlex.quote(code),timeout=90))
 s.get(F+'/VISUALIZATION_CPU_CHECKS_V128.json',str(L/'VISUALIZATION_CPU_CHECKS_V128.json'))
finally:c.close()
start=L/'VIDEO_DELIVERY_START_V128.json'
if not start.exists():
 with (L/'video-delivery-v128.log').open('ab') as log:
  p=subprocess.Popen([sys.executable,'-u',str(L/'relay_success_videos_v128.py')],stdout=log,stderr=subprocess.STDOUT,
   creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),cwd=str(L))
 result=dict(pid=p.pid,epoch=time.time(),script='relay_success_videos_v128.py',status_file=str(L/'VIDEO_DELIVERY_STATUS_V128.json'))
 start.write_text(json.dumps(result,indent=2),encoding='utf-8');print(result)
else:print(start.read_text(encoding='utf-8'))
