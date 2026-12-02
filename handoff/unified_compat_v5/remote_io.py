from pathlib import Path
import sys,paramiko
ROOT=Path(__file__).resolve().parent
REMOTE='/root/blockdata/qawm-paper-results/unified-compat-v5-20261106'
PY='/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python'
def connect():
    c=paramiko.SSHClient();c.load_system_host_keys();c.connect('ssh-cn-huabei1.ebcloud.com',port=32914,username='root',key_filename=str(Path.home()/'.ssh/id_rsa'),timeout=25);return c
if __name__=='__main__':
    c=connect();s=c.open_sftp()
    if sys.argv[1]=='run':
        try:s.mkdir(REMOTE)
        except IOError:pass
        for f in ROOT.iterdir():
            if f.is_file() and f.suffix in ('.py','.json','.txt'):s.put(str(f),REMOTE+'/'+f.name)
        _,o,e=c.exec_command(PY+' -u '+REMOTE+'/audit.py '+' '.join(sys.argv[2:]),timeout=600)
        for line in o:print(line,end='',flush=True)
        print(e.read().decode(),flush=True);rc=o.channel.recv_exit_status();c.close();sys.exit(rc)
    if sys.argv[1]=='fetch':
        import stat
        def fetch(r,l):
            l.mkdir(parents=True,exist_ok=True)
            for a in s.listdir_attr(r):
                if a.filename=='__pycache__':continue
                if stat.S_ISDIR(a.st_mode):fetch(r+'/'+a.filename,l/a.filename)
                else:s.get(r+'/'+a.filename,str(l/a.filename))
        fetch(REMOTE,ROOT)
    c.close()
