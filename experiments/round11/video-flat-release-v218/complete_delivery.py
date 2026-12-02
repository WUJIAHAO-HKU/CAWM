from pathlib import Path
import sys,time,json,subprocess,paramiko
D=Path(__file__).resolve().parent;name=sys.argv[1]
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/video-flat-release-v218/'+name
started=time.time()
while True:
 c=paramiko.SSHClient();c.load_system_host_keys()
 c.connect('ssh-cn-huabei1.ebcloud.com',port=32914,username='root',key_filename=str(Path.home()/'.ssh/id_rsa'),timeout=15)
 s=c.open_sftp();ready=False
 for fn in ['exception.txt','FINALIZE_ERROR.txt']:
  try:
   with s.open(R+'/'+fn) as f:error=f.read().decode()
  except OSError:continue
  raise RuntimeError(error)
 try:s.stat(R+'/DELIVERY_READY.json');ready=True
 except OSError:pass
 c.close()
 if ready:break
 if time.time()-started>7200:raise TimeoutError('Delivery not ready in two hours; inspect current capture.')
 time.sleep(15)
for script in ['download_full.py','verify_delivery.py','package_delivery.py']:
 subprocess.run([sys.executable,str(D/script),name],check=True)
(D/(name+'-delivery-status.json')).write_text(json.dumps(dict(ready=True,run=name,archive=str(D/(name+'-flat-platform-delivery.zip'))),indent=2))
print('LOCAL_DELIVERY_READY',name,flush=True)
