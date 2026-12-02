from pathlib import Path
import paramiko,json,hashlib,shlex,sys
D=Path(__file__).resolve().parent;L=D/'visual_evidence_v3';R='/root/blockdata/qawm-paper-results/visual-evidence-v3-20261106'
PY='/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python'
c=paramiko.SSHClient();c.load_system_host_keys();c.connect('ssh-cn-huabei1.ebcloud.com',port=32914,username='root',key_filename=str(Path.home()/'.ssh/id_rsa'),timeout=20)
s=c.open_sftp()
def mkdir(p):
    try:s.stat(p)
    except FileNotFoundError:mkdir(p.rsplit('/',1)[0]);s.mkdir(p)
def run(cmd):
    _,out,err=c.exec_command(cmd,timeout=240)
    text=out.read().decode(errors='replace');e=err.read().decode(errors='replace');code=out.channel.recv_exit_status()
    if e:print(e[-1000:])
    if code:raise RuntimeError(text[-2000:]+e[-1000:])
    return text
mkdir(R)
if sys.argv[1]=='upload':
    for p in L.rglob('*'):
        if not p.is_file() or any(x in p.parts for x in ['__pycache__','reproduced','native_compatible_synthetic']):continue
        dest=R+'/'+p.relative_to(L).as_posix();mkdir(dest.rsplit('/',1)[0]);s.put(str(p),dest)
    print('audit sources uploaded')
elif sys.argv[1]=='verify':
    cmd='cd '+R+' && '+PY+' scripts/validate_evidence.py && '+PY+' scripts/export_native_compatible.py /root/blockdata/qawm-paper-results/synthetic-v2-20261106/synthetic/full_records/episodes/stable_release'
    print(run(cmd))
    code="""from pathlib import Path
import json,hashlib
r=Path(%r);data=json.loads((r/'VIDEO_REGISTRY.json').read_text());checks=[]
for v in data['videos']:
 p=Path(v['remote']);checks.append(dict(path=str(p),exists=p.exists(),hash_matches=p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==v['sha256']))
for name in ['belief.jsonl','probe.json','search.jsonl','schedule.json','native-r1/trace.jsonl']:
 a=Path('/root/blockdata/qawm-video-v225')/name;b=r/'sources/v225'/name
 checks.append(dict(path=str(a),exists=a.exists(),hash_matches=a.exists() and hashlib.sha256(a.read_bytes()).hexdigest()==hashlib.sha256(b.read_bytes()).hexdigest()))
f=Path(data['native_frames_remote']);result=dict(checks=checks,frame_directory_exists=f.exists(),frame_files=sum(p.is_file() for p in f.iterdir()) if f.exists() else 0)
assert all(x['hash_matches'] for x in checks)
(r/'reports/remote_video_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
"""%R
    print(run('python3 -c '+shlex.quote(code)))
    for name in ['validation.json','diagnostic_values.json','native_compatibility.json','remote_video_check.json']:
        s.get(R+'/reports/'+name,str(L/'reports'/name))
elif sys.argv[1]=='render':print(run('cd '+R+' && '+PY+' scripts/reproduce_all_numeric_figures.py'))
c.close()
