"""Authorized CPU-only synthetic fixture generation and transfer."""
from pathlib import Path
import paramiko,shlex,json,sys
D=Path(__file__).resolve().parent;L=D/'results_archive_v2';R='/root/blockdata/qawm-paper-results/synthetic-v2-20261106'
PY='/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python'
c=paramiko.SSHClient();c.load_system_host_keys();c.connect('ssh-cn-huabei1.ebcloud.com',port=32914,username='root',key_filename=str(Path.home()/'.ssh/id_rsa'),timeout=20)
s=c.open_sftp()
def mkdir(p):
    try:s.stat(p)
    except FileNotFoundError:mkdir(p.rsplit('/',1)[0]);s.mkdir(p)
def run(command):
    _,out,err=c.exec_command('cd '+shlex.quote(R)+' && '+command,timeout=300)
    for line in iter(out.readline,''):print(line.rstrip(),flush=True)
    error=err.read().decode(errors='replace');code=out.channel.recv_exit_status()
    if error:print(error[-2000:],flush=True)
    if code:raise RuntimeError('remote command exit '+str(code))
mkdir(R)
mode=sys.argv[1]
if mode=='upload':
    for p in L.rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts or 'reproduced' in p.parts or p.relative_to(L).as_posix().startswith('synthetic/full_records/'):continue
        dest=R+'/'+p.relative_to(L).as_posix()
        try:
            remote=s.stat(dest)
            if remote.st_size==p.stat().st_size and remote.st_mtime>=int(p.stat().st_mtime):continue
        except FileNotFoundError:pass
        mkdir(dest.rsplit('/',1)[0]);s.put(str(p),dest)
    print('source archive uploaded',flush=True)
elif mode=='generate':run(PY+' scripts/generate_fixtures.py && '+PY+' scripts/validate_fixtures.py')
elif mode=='validate':run('python3 scripts/seal.py && python3 scripts/validate.py && python3 scripts/recompute.py && '+PY+' scripts/validate_fixtures.py && '+PY+' scripts/test_episode_contract.py')
elif mode=='figures':run(PY+' scripts/reproduce_figures.py && '+PY+' scripts/preview_fixtures.py')
elif mode=='download':
    import stat
    def get(remote,local):
        local.mkdir(parents=True,exist_ok=True)
        for item in s.listdir_attr(remote):
            if item.filename in ['__pycache__','reproduced']:continue
            if stat.S_ISDIR(item.st_mode):get(remote+'/'+item.filename,local/item.filename)
            else:s.get(remote+'/'+item.filename,str(local/item.filename))
    get(R,L);print('downloaded complete generated archive')
elif mode=='preview':
    (L/'reproduced').mkdir(exist_ok=True)
    for name in ['synthetic_fixture_preview.png','synthetic_fixture_preview.pdf']:
        s.get(R+'/reproduced/'+name,str(L/'reproduced'/name))
elif mode=='bundle':
    code="""from pathlib import Path
import zipfile,json
r=Path.cwd();z=r.parent/'QAWM_SYNTHETIC_TEST_v2_20261106.zip'
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as out:
 for p in sorted(r.rglob('*')):
  if not p.is_file() or '__pycache__' in p.parts:continue
  rel=p.relative_to(r).as_posix()
  if rel.startswith('reproduced/') and p.name not in ['synthetic_fixture_preview.png','synthetic_fixture_preview.pdf','summary.json']:continue
  out.write(p,rel)
print(json.dumps(dict(archive=str(z),bytes=z.stat().st_size)))
"""
    run('python3 -c '+shlex.quote(code))
    z=D/'QAWM_SYNTHETIC_TEST_v2_20261106.zip';s.get(R.rsplit('/',1)[0]+'/'+z.name,str(z))
    import zipfile
    with zipfile.ZipFile(z) as a:
        assert a.testzip() is None
        for item in a.infolist():assert (L/item.filename).resolve().is_relative_to(L.resolve())
        a.extractall(L)
    print('archive downloaded, checked and extracted',flush=True)
c.close()
