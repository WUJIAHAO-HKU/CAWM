"""Verified SSH byte stream avoiding per-packet SFTP file transactions."""
import hashlib,json,shlex,time

def transfer(source_client,target_client,source,destination,expected_sha256,max_bytes=64*1024*1024):
    if not source.startswith('/opt/qawm-contact/round11/rigid-position600-v182/exports/'):
        raise ValueError('Source outside registered repaired exports')
    root='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance/jobs/'
    if not destination.startswith(root) or '..' in destination.split('/'):
        raise ValueError('Destination outside native model jobs')
    receiver='''from pathlib import Path
import sys,hashlib,json,os
p=Path(sys.argv[1]);expected=sys.argv[2];limit=int(sys.argv[3]);p.parent.mkdir(parents=True,exist_ok=True)
tmp=p.with_name(p.name+'.stream.pending');h=hashlib.sha256();total=0
with tmp.open('wb') as f:
 while True:
  chunk=sys.stdin.buffer.read(1024*1024)
  if not chunk:break
  total+=len(chunk)
  if total>limit:raise RuntimeError('Transfer bound exceeded')
  h.update(chunk);f.write(chunk)
 f.flush();os.fsync(f.fileno())
if h.hexdigest()!=expected:raise RuntimeError('Stream SHA mismatch; original preserved')
tmp.replace(p);print(json.dumps(dict(bytes=total,sha256=h.hexdigest())))
'''
    incoming=source_client.get_transport().open_session(timeout=30)
    outgoing=target_client.get_transport().open_session(timeout=30)
    incoming.settimeout(60);outgoing.settimeout(60)
    started=time.perf_counter();digest=hashlib.sha256();total=0
    try:
        outgoing.exec_command('python3 -c '+shlex.quote(receiver)+' '+shlex.quote(destination)+' '+shlex.quote(expected_sha256)+' '+str(max_bytes))
        incoming.exec_command('cat -- '+shlex.quote(source))
        while True:
            data=incoming.recv(1024*1024)
            if not data:break
            total+=len(data)
            if total>max_bytes:raise RuntimeError('Source size exceeds transfer bound')
            digest.update(data);outgoing.sendall(data)
        if incoming.recv_exit_status()!=0:raise RuntimeError(incoming.recv_stderr(3000).decode(errors='replace'))
        if digest.hexdigest()!=expected_sha256:raise RuntimeError('Source changed during verified stream')
        outgoing.shutdown_write()
        output=outgoing.makefile('rb').read().decode()
        if outgoing.recv_exit_status()!=0:raise RuntimeError(outgoing.recv_stderr(4000).decode(errors='replace'))
        result=json.loads(output);assert result['bytes']==total and result['sha256']==expected_sha256
        result.update(wall_s=time.perf_counter()-started,source=source,destination=destination)
        return result
    finally:
        incoming.close();outgoing.close()
