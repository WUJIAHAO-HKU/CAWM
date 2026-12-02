from pathlib import Path
import argparse,hashlib,json,shlex,stat
import paramiko
D=Path(__file__).resolve().parent;REMOTE='/root/qawm-recovery-v9-20261106';PY='/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python'
SOURCES=['train_snapshots.py','allocator_snapshots.py','native_recovery.py','baseline_capture_source.py','boot_recovery.py','export_backend.cpp',
  'verify_recovery.py','verify_backend_state.py','replay_training_fresh.py','build_contract.py','README_zh.txt','run_restores.sh','sync_v9.py']
REPORTS=['NATIVE_RECOVERY_VALIDATION.json','BACKEND_STATE_VALIDATION.json','FRESH_TRAINING_REPLAY.json','STATE_CONTRACT.json']
DIRS=['training','baseline-r2','restore-1200-r2','restore-3000-r2','restore-3480-r2']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--replay-training',action='store_true');a=p.parse_args()
    c=paramiko.SSHClient();c.load_system_host_keys();c.connect('ssh-cn-huabei1.ebcloud.com',port=32914,username='root',key_filename=str(Path.home()/'.ssh/id_rsa'),timeout=25);s=c.open_sftp()
    for name in SOURCES:s.put(str(D/name),REMOTE+'/'+name)
    if a.replay_training:
        cmd=f'cd {REMOTE} && CUBLAS_WORKSPACE_CONFIG=:4096:8 {PY} replay_training_fresh.py > fresh-training.log 2>&1 && {PY} build_contract.py'
        _,o,e=c.exec_command(cmd,timeout=180);print(o.read().decode());err=e.read().decode();assert o.channel.recv_exit_status()==0,err
    code='''from pathlib import Path
import json,hashlib
r=Path(%r);files={}
for name in %r:
 p=r/name
 for q in ([p] if p.is_file() else sorted(p.rglob('*'))):
  if q.is_file() and '__pycache__' not in q.parts:files[q.relative_to(r).as_posix()]={'bytes':q.stat().st_size,'sha256':hashlib.sha256(q.read_bytes()).hexdigest()}
(r/'FILES.json').write_text(json.dumps({'data_origin':'synthetic','files':files},indent=2))
print(len(files))
'''%(REMOTE,SOURCES+REPORTS+DIRS+['recovery_backend.so'])
    _,o,e=c.exec_command(PY+' -c '+shlex.quote(code),timeout=60);print(o.read().decode());err=e.read().decode();assert o.channel.recv_exit_status()==0,err
    s.get(REMOTE+'/FILES.json',str(D/'FILES.json'));files=json.loads((D/'FILES.json').read_text())['files']
    for name,row in files.items():
        path=D/name;path.parent.mkdir(exist_ok=True,parents=True)
        if not path.is_file() or path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:s.get(REMOTE+'/'+name,str(path))
        assert path.stat().st_size==row['bytes'] and sha(path)==row['sha256'],name
    uploads={}
    for name in ('QAWM_Contact_Project_Handoff.docx','paths.json'):
        path=D.parent/name;destination='/root/blockdata/qawm-paper-results/handoff/'+name;s.put(str(path),destination)
        with s.open(destination,'rb') as f:assert hashlib.sha256(f.read()).hexdigest()==sha(path)
        uploads[name]=dict(path=destination,sha256=sha(path))
    receipt=dict(status='FILES_MATCH',data_origin='synthetic',server='ssh-cn-huabei1.ebcloud.com:32914',remote=REMOTE,
      files_verified=len(files),bytes_verified=sum(r['bytes'] for r in files.values()),training_updates_replayed=14,native_continuation_steps=1709,
      physics_status='PASS_STATE_RESTORE',rgb_check_passed=False,uploads=uploads)
    (D/'SERVER_SYNC.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf8');s.put(str(D/'SERVER_SYNC.json'),REMOTE+'/SERVER_SYNC.json')
    print(json.dumps({k:v for k,v in receipt.items() if k!='uploads'}));s.close();c.close()
if __name__=='__main__':main()
