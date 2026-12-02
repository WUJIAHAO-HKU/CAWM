from pathlib import Path
import hashlib,json,stat,shlex
from remote import connect,ROOT,PY
D=Path(__file__).resolve().parent;c=connect();s=c.open_sftp()
s.put(str(D/'verify_execution.py'),ROOT+'/verify_execution.py')
_,o,e=c.exec_command('cd '+ROOT+' && '+PY+' verify_execution.py --allow-incomplete');stdout=o.read().decode();stderr=e.read().decode();code=o.channel.recv_exit_status()
(D/'SERVER_VERIFY.json').write_text(json.dumps(dict(exit_code=code,stdout=stdout,stderr=stderr),indent=2))
if code:raise RuntimeError(stderr+stdout)
def download(remote,local):
    local.mkdir(parents=True,exist_ok=True)
    for a in s.listdir_attr(remote):
        if a.filename=='__pycache__':continue
        rp=remote+'/'+a.filename;lp=local/a.filename
        if stat.S_ISDIR(a.st_mode):download(rp,lp)
        elif not (local==D and lp.suffix=='.py'):s.get(rp,str(lp))
download(ROOT,D)
_,o,e=c.exec_command('cd '+ROOT+' && '+PY+' verify_execution.py');out=o.read().decode();err=e.read().decode();status=o.channel.recv_exit_status()
(D/'STRICT_GATE_CHECK.json').write_text(json.dumps(dict(exit_code=status,expected_exit_code=1,full_chain_not_complete=True,stdout=out,stderr=err),indent=2))
assert status==1
s.close();c.close();print('Downloaded execution records; structural audit passed, complete-chain gate correctly returned 1.')
