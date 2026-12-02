"""Complete one verified capture without changing or rerunning its physics."""
from pathlib import Path
import sys,time,json,subprocess,paramiko
D=Path(__file__).resolve().parent;name=sys.argv[1]
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/video-full-architecture-v217'
PY='/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python'
c=paramiko.SSHClient();c.load_system_host_keys();c.connect('ssh-cn-huabei1.ebcloud.com',port=32914,username='root',key_filename=str(Path.home()/'.ssh/id_rsa'),timeout=15)
s=c.open_sftp();deadline=time.time()+5400
while time.time()<deadline:
 try:
  with s.open(R+'/'+name+'/exception.txt') as f:raise RuntimeError(f.read().decode())
 except FileNotFoundError:pass
 try:
  with s.open('/root/blockdata/qawm-video-v217-finalize-'+name.replace('dense-','')+'.log') as f:log=f.read().decode()
  if 'Traceback (most recent call last)' in log:raise RuntimeError(log[-3000:])
 except FileNotFoundError:pass
 try:
  with s.open(R+'/'+name+'-videos/VIDEO_MANIFEST.json') as f:m=json.load(f)
  assert m['result']['passed'];break
 except FileNotFoundError:time.sleep(20)
else:raise TimeoutError('Capture/export did not finish within the monitoring window')
_,o,e=c.exec_command(PY+' '+R+'/package_records.py '+name,timeout=120)
print(o.read().decode());err=e.read().decode();status=o.channel.recv_exit_status()
if status:raise RuntimeError(err)
s.close();c.close()
subprocess.run([sys.executable,str(D/'download_videos.py'),name],check=True)
subprocess.run([sys.executable,str(D/'package_delivery.py'),name],check=True)
print('DELIVERY_READY',D/(name+'-videos'),flush=True)
