"""Stream public data between the two SSH hosts; no local large-file staging."""
import hashlib
import json
from pathlib import Path
import posixpath
import socket
import time
import paramiko

KEY=str(Path.home()/'.ssh/soa_machinelearning')
SOURCE='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
DEST='/opt/qawm-contact/round11/contact-data-v3'
LOG=Path(__file__).with_name('PUBLIC_TRANSFER_STATUS.json')
SEEDS={2026111105:'contact-equilibrium-random-v2',2026111106:'contact-equilibrium-random-v2',
       **{seed:'contact-equilibrium-random-v3' for seed in range(2026111115,2026111123)},
       **{seed:'contact-equilibrium-random-v4' for seed in range(2026111130,2026111133)}}

def connection(host,port):
    c=paramiko.SSHClient();c.load_system_host_keys()
    forwarded_socket=None
    route_file=Path(__file__).with_name('OFF_CAMPUS_ROUTES_V170.json')
    if route_file.exists():
        routes=json.loads(route_file.read_text(encoding='utf-8'))
        if routes.get('expires_epoch',0)>time.time():
            for route in routes.get('routes',[]):
                if route['host']==host and route['port']==port:
                    if route['local_host']!='127.0.0.1':
                        raise RuntimeError('Off-campus forwarding must stay on loopback')
                    forwarded_socket=socket.create_connection(('127.0.0.1',route['local_port']),timeout=15)
                    break
    try:
        c.connect(host,port=port,username='root',key_filename=KEY,look_for_keys=False,allow_agent=False,
                  timeout=15,auth_timeout=15,banner_timeout=15,sock=forwarded_socket)
    except Exception:
        if forwarded_socket is not None:forwarded_socket.close()
        c.close()
        raise
    c.get_transport().set_keepalive(20)
    return c

def read(sftp,path):
    with sftp.open(path) as f:return json.loads(f.read().decode())

def mkdir(sftp,path):
    parts=path.strip('/').split('/');current=''
    for part in parts:
        current+='/'+part
        try:sftp.mkdir(current)
        except IOError:sftp.stat(current)

def copy(s,d,src,dst):
    if not posixpath.normpath(src).startswith(SOURCE+'/') or not posixpath.normpath(dst).startswith(DEST+'/'):
        raise RuntimeError('Public transfer path escaped its declared roots')
    mkdir(d,posixpath.dirname(dst))
    try:
        if d.stat(dst).st_size==s.stat(src).st_size:return
    except IOError:pass
    with s.open(src,'rb') as source,d.open(dst+'.pending','wb') as target:
        target.set_pipelined(True)
        source.prefetch(s.stat(src).st_size)
        while True:
            chunk=source.read(1024*1024)
            if not chunk:break
            target.write(chunk)
    d.posix_rename(dst+'.pending',dst)

def safe_name(name):
    if posixpath.basename(name)!=name or name in ('.','..'):raise RuntimeError('Unsafe manifest member')
    return name

def main():
    pending=dict(SEEDS);complete=[];skipped=[];finalized=False;deadline=time.time()+12*3600
    while pending and time.time()<deadline:
        source=target=None
        try:
            source=connection('219.223.181.7',25118);target=connection('10.103.9.37',50791)
            s=source.open_sftp();d=target.open_sftp()
            for seed,cohort in list(pending.items()):
                root=SOURCE+'/'+cohort;remote=root+'/targets/'+str(seed)
                try:ready=read(s,remote+'/TARGETS_READY.json')
                except IOError:
                    try:
                        attempt=read(s,root+'/attempts/'+str(seed)+'/STATUS.json')
                        if attempt.get('status') in ('error','QA_stopped') and attempt.get('safe_transitions',0)<4:
                            skipped.append(dict(seed=seed,outcome=attempt['status'],safe_transitions=attempt.get('safe_transitions',0),
                                                original_attempt_retained=True))
                            del pending[seed]
                    except IOError:pass
                    continue
                public=posixpath.normpath(ready['public_training_shard'])
                manifest=posixpath.dirname(public)+'/manifest.json';dm=read(s,manifest);fm=read(s,remote+'/manifest.json')
                out=DEST+'/'+str(seed)
                copy(s,d,manifest,out+'/dataset/manifest.json')
                copy(s,d,public,out+'/dataset/'+safe_name(dm['episodes'][0]['shard']))
                copy(s,d,remote+'/manifest.json',out+'/targets/manifest.json')
                for e in fm['episodes']:
                    for field in ('shard','measurement_cache','report'):
                        name=safe_name(e[field]);copy(s,d,remote+'/'+name,out+'/targets/'+name)
                for name in ('visual-attachment.pt','scalar-rewards.pt','TARGETS_READY.json'):
                    copy(s,d,remote+'/'+name,out+'/targets/'+name)
                with d.open(out+'/TERMINAL.json','w') as f:f.write(json.dumps(dict(phase='public_targets_transferred',seed=seed,private_diagnostics_copied=False)))
                complete.append(seed);del pending[seed]
            s.close();d.close()
            if not finalized and all(seed in complete for seed in (2026111105,2026111106)):
                _,stdout,stderr=target.exec_command('/opt/qawm-contact/envs/train/bin/python /opt/qawm-contact/round11/finalize_matched_data.py',timeout=120)
                result=stdout.channel.recv_exit_status()
                message=stdout.read().decode()+stderr.read().decode()
                if result:raise RuntimeError('Matched data finalization failed: '+message[-3500:])
                finalized=True
            LOG.write_text(json.dumps(dict(phase='running' if pending else 'complete',transferred=complete,skipped=skipped,pending=list(pending),
                                           initial_matched_dataset_finalized=finalized,epoch=time.time()),indent=2),encoding='utf-8')
        except Exception as error:
            LOG.write_text(json.dumps(dict(phase='retrying_connection_or_reporting_error',error=repr(error),transferred=complete,
                                          pending=list(pending),initial_matched_dataset_finalized=finalized,epoch=time.time()),indent=2),encoding='utf-8')
            # Source/target validation failures need inspection, not hidden
            # repeated mutations of a half-written finalized scientific dataset.
            if isinstance(error,RuntimeError):raise
        finally:
            if source:source.close()
            if target:target.close()
        if pending:time.sleep(20)

if __name__=='__main__':main()
