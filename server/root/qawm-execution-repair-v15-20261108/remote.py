"""Small SSH helper. Credentials come only from the configured local key."""
from pathlib import Path
import argparse,paramiko,shlex,sys
sys.stdout.reconfigure(encoding='utf-8')
HOST='ssh-cn-huabei1.ebcloud.com'
ROOT='/root/qawm-execution-repair-v15-20261108'
PY='/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python'
def connect():
    c=paramiko.SSHClient();c.load_system_host_keys()
    c.connect(HOST,port=32914,username='root',key_filename=str(Path.home()/'.ssh/id_rsa'),timeout=20)
    return c
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',nargs='?');p.add_argument('--upload',nargs='*');a=p.parse_args()
    c=connect()
    if a.upload:
        _,o,e=c.exec_command('mkdir -p '+ROOT);o.channel.recv_exit_status()
        with c.open_sftp() as s:
            for f in a.upload:s.put(f,ROOT+'/'+Path(f).name)
    if a.command:
        _,o,e=c.exec_command(a.command,timeout=300)
        print(o.read().decode(errors='replace'));print(e.read().decode(errors='replace'))
        print('EXIT',o.channel.recv_exit_status())
    c.close()
