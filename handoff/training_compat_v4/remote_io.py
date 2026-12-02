from pathlib import Path
import paramiko,sys
ROOT=Path(__file__).resolve().parent
REMOTE='/root/blockdata/qawm-paper-results/training-compat-v4-20261106'
PY='/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python'
def connect():
    c=paramiko.SSHClient();c.load_system_host_keys()
    c.connect('ssh-cn-huabei1.ebcloud.com',port=32914,username='root',key_filename=str(Path.home()/'.ssh/id_rsa'),timeout=20)
    return c
if __name__=='__main__':
    c=connect();s=c.open_sftp()
    if sys.argv[1]=='run':
        for d in (REMOTE,REMOTE+'/sources'):
            try:s.mkdir(d)
            except IOError:pass
        for f in ROOT.glob('*.py'):s.put(str(f),REMOTE+'/'+f.name)
        for f in ROOT.glob('*.txt'):
            if f.name!='inspection.txt':s.put(str(f),REMOTE+'/'+f.name)
        for f in (ROOT/'sources').glob('*'):s.put(str(f),REMOTE+'/sources/'+f.name)
        cmd=f'{PY} -u {REMOTE}/verify_training.py '+(' '.join(sys.argv[2:]))
        _,out,err=c.exec_command(cmd,timeout=300)
        for line in out:print(line,end='',flush=True)
        print(err.read().decode(),flush=True);rc=out.channel.recv_exit_status()
        for name in ('validation.json','contract.json','files.json','README_zh.txt'):
            try:s.get(REMOTE+'/'+name,str(ROOT/name))
            except IOError:pass
        c.close();sys.exit(rc)
    if sys.argv[1]=='fetch':
        def getdir(remote,local):
            import stat
            local.mkdir(exist_ok=True,parents=True)
            for e in s.listdir_attr(remote):
                if e.filename=='__pycache__':continue
                if stat.S_ISDIR(e.st_mode):getdir(remote+'/'+e.filename,local/e.filename)
                else:s.get(remote+'/'+e.filename,str(local/e.filename))
        getdir(REMOTE,ROOT)
    c.close()
