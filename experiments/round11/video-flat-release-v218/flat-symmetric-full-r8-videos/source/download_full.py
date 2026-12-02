from pathlib import Path
import json,sys,paramiko,hashlib,concurrent.futures
D=Path(__file__).resolve().parent;name=sys.argv[1]
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/video-flat-release-v218/'+name+'-videos'
O=D/(name+'-videos');O.mkdir(exist_ok=True)
def connect():
 c=paramiko.SSHClient();c.load_system_host_keys();c.connect('ssh-cn-huabei1.ebcloud.com',port=32914,username='root',key_filename=str(Path.home()/'.ssh/id_rsa'),timeout=15);return c
c=connect();s=c.open_sftp()
with s.open(R+'/VIDEO_MANIFEST.json') as f:m=json.load(f)
(O/'VIDEO_MANIFEST.json').write_text(json.dumps(m,indent=2))
for f in s.listdir(R):
 if f.endswith(('.json','.py','.jpg')):s.get(R+'/'+f,str(O/f))
c.close()
def fetch(item):
 dst=O/item['name'];pending=dst.with_suffix('.pending')
 c=connect();s=paramiko.SFTPClient.from_transport(c.get_transport(),window_size=64*1024*1024)
 s.get(R+'/'+item['name'],str(pending),max_concurrent_prefetch_requests=32);c.close()
 assert hashlib.sha256(pending.read_bytes()).hexdigest()==item['sha256'];pending.replace(dst)
 print('Verified',item['name'],flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(fetch,m['files']+m['records']))
