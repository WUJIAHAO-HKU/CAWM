from pathlib import Path
import json,paramiko,time,concurrent.futures,hashlib
D=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/video-full-architecture-v216'
out=D/'illustrative-videos';out.mkdir(exist_ok=True)
def connect():
    c=paramiko.SSHClient();c.load_system_host_keys()
    c.connect('ssh-cn-huabei1.ebcloud.com',port=32914,username='root',
              key_filename=str(Path.home()/'.ssh/id_rsa'),timeout=15)
    return c
c=connect();s=c.open_sftp()
for attempt in range(60):
    try:
        with s.open(R+'/illustrative-videos/VIDEO_MANIFEST.json') as f:manifest=json.load(f)
        if manifest['events']['open']==33 and manifest['events']['shear']==49:break
    except FileNotFoundError:pass
    time.sleep(5)
else:raise RuntimeError('Corrected renderer not complete')
(out/'VIDEO_MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
for name in ['MECHANISM_EVENTS.json','ILLUSTRATIVE_BUDGET_SCHEDULE.json']:
    s.get(R+'/illustrative-videos/'+name,str(out/name))
s.close();c.close()
print('Corrected renderer ready',manifest['events'],flush=True)
def download(row):
    p=out/row['name']
    if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']:return
    c=connect();s=paramiko.SFTPClient.from_transport(c.get_transport(),window_size=64*1024*1024)
    t=time.time();temp=p.with_suffix('.pending.mp4')
    s.get(R+'/illustrative-videos/'+row['name'],str(temp),max_concurrent_prefetch_requests=32)
    c.close()
    assert hashlib.sha256(temp.read_bytes()).hexdigest()==row['sha256']
    temp.replace(p);print('Downloaded',row['name'],round(time.time()-t,1),'s',flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:list(ex.map(download,manifest['files']))
print('FINAL VIDEOS READY',flush=True)
