from pathlib import Path
import sys,json,paramiko,hashlib,concurrent.futures,time
D=Path(__file__).resolve().parent;name=sys.argv[1]
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/video-full-architecture-v217'
out=D/(name+'-videos');out.mkdir(exist_ok=True)
def connect():
 c=paramiko.SSHClient();c.load_system_host_keys();c.connect('ssh-cn-huabei1.ebcloud.com',port=32914,username='root',key_filename=str(Path.home()/'.ssh/id_rsa'),timeout=15);return c
c=connect();s=c.open_sftp()
with s.open(R+'/'+name+'-videos/VIDEO_MANIFEST.json') as f:m=json.load(f)
(out/'VIDEO_MANIFEST.json').write_text(json.dumps(m,indent=2))
for f in ['RESULT.json','MOTION_AUDIT.json','script_snapshot.py','demo_bridge_snapshot.py','release_fixture_snapshot.py']:
 s.get(R+'/'+name+'/'+f,str(out/f))
for f in ['effective-physics.json','DEMO_SOLVER_OVERRIDE.json','REACTION_COMPENSATION.json','RELEASE_FIXTURE.json','DISCLOSURE.json','RAW_CAPTURE_DISCLOSURE.json','ILLUSTRATIVE_BUDGET_SCHEDULE.json']:
 s.get(R+'/'+name+'-videos/'+f,str(out/f))
s.close();c.close()
def fetch(r):
 dst=out/r['name'];tmp=dst.with_suffix('.pending.mp4')
 if dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest()==r['sha256']:return
 c=connect();s=paramiko.SFTPClient.from_transport(c.get_transport(),window_size=64*1024*1024)
 s.get(R+'/'+name+'-videos/'+r['name'],str(tmp),max_concurrent_prefetch_requests=32)
 c.close();assert hashlib.sha256(tmp.read_bytes()).hexdigest()==r['sha256'];tmp.replace(dst)
 print('Downloaded',r['name'],flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(fetch,m['files']+m.get('records',[])))
print('READY',out,flush=True)
