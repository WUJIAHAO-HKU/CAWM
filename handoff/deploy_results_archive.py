"""Upload the sealed synthetic archive; no credentials bundled or GPU jobs touched."""
from pathlib import Path
import json,hashlib,shlex,paramiko,datetime
D=Path(__file__).resolve().parent
L=D/'results_archive_v1'
R='/root/blockdata/qawm-paper-results/synthetic-v1-20261106'
c=paramiko.SSHClient();c.load_system_host_keys()
c.connect('ssh-cn-huabei1.ebcloud.com',port=32914,username='root',key_filename=str(Path.home()/'.ssh/id_rsa'),timeout=20)
def run(cmd):
    _,out,err=c.exec_command(cmd,timeout=60)
    output=out.read().decode(errors='replace');error=err.read().decode(errors='replace');code=out.channel.recv_exit_status()
    if code:raise RuntimeError(f'Command failed ({code}): {error[-1500:]} {output[-1500:]}')
    return output
s=c.open_sftp()
def mkdir(path):
    try:s.stat(path)
    except FileNotFoundError:
        mkdir(path.rsplit('/',1)[0]);s.mkdir(path)
mkdir(R)
manifest=json.loads((L/'MANIFEST.json').read_text())
files=[L/r['path'] for r in manifest['files']]+[L/'MANIFEST.json']
need=sum(p.stat().st_size for p in files)
free=int(run("df -Pk /root/blockdata | tail -1 | awk '{print $4}'").strip())*1024
assert free>need*3,f'Not enough disk headroom: {free}, package {need}'
for p in files:
    dest=R+'/'+p.relative_to(L).as_posix();mkdir(dest.rsplit('/',1)[0]);s.put(str(p),dest)
result=run(f'cd {shlex.quote(R)} && python3 scripts/validate.py && python3 scripts/recompute.py && python3 scripts/test_validation.py')
deps=run("/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python -c "+shlex.quote("import importlib.util,json; print(json.dumps({m:importlib.util.find_spec(m) is not None for m in ['numpy','matplotlib','h5py','jsonschema']}))"))
receipt=dict(server='ssh-cn-huabei1.ebcloud.com:32914',remote_root=R,
    uploaded_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),files=len(files),bytes=need,
    manifest_sha256=hashlib.sha256((L/'MANIFEST.json').read_bytes()).hexdigest(),validation_output=result,plot_runtime_dependencies=json.loads(deps))
(L/'reports/remote_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
s.put(str(L/'reports/remote_receipt.json'),R+'/reports/remote_receipt.json')
s.get(R+'/reports/validation.json',str(L/'reports/remote_validation.json'))
print(json.dumps(receipt,ensure_ascii=False,indent=2));c.close()
