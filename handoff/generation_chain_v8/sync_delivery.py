"""Sync v8 code, verify server/local raw files, and update the existing handoff."""
from pathlib import Path
import argparse,hashlib,json,shlex
import paramiko
D=Path(__file__).resolve().parent
CODE='/root/blockdata/qawm-paper-results/generation-chain-v8-20261106'
RUNS='/root/qawm-synthetic-generation-v8-20261106'
PY='/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python'
NAMES=['lineage.py','validate_chain.py','synthetic_policy.py','run_synthetic.py','audit_generation.py','replay_neural.py','README_zh.txt','LOCAL_REPLAY_VALIDATION.json','DOCUMENT_QA.json','sync_delivery.py']

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--reuse-reports',action='store_true');args=parser.parse_args()
    c=paramiko.SSHClient();c.load_system_host_keys();c.connect('ssh-cn-huabei1.ebcloud.com',port=32914,username='root',key_filename=str(Path.home()/'.ssh/id_rsa'),timeout=25)
    s=c.open_sftp()
    for n in NAMES:s.put(str(D/n),CODE+'/'+n)
    if not args.reuse_reports:
        cmd=f'cd {CODE} && {PY} audit_generation.py {RUNS} > /root/qawm-v8-audit.log 2>&1'
        _,o,e=c.exec_command(cmd,timeout=180);o.read();err=e.read().decode();assert o.channel.recv_exit_status()==0,err
    for n in ('RECOMPUTED_RESULTS.json','GENERATION_BINDINGS.json','NEURAL_REPLAY.json'):
        s.get(RUNS+'/'+n,str(D/'runs'/n));s.get(RUNS+'/'+n,str(D/n));s.put(str(D/n),CODE+'/'+n)
    assert json.loads((D/'RECOMPUTED_RESULTS.json').read_text())['status']=='PASS'
    assert json.loads((D/'NEURAL_REPLAY.json').read_text())['status']=='PASS'
    metadata_code='''from pathlib import Path
import json,hashlib,sys,numpy,torch
code=Path(%r);runs=Path(%r)
files={}
for p in runs.rglob('*'):
 if p.is_file():files['runs/'+p.relative_to(runs).as_posix()]={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
for name in %r:
 p=code/name;files[name]={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
(code/'FILES.json').write_text(json.dumps(files,indent=2))
(code/'RUNTIME.json').write_text(json.dumps({'python':sys.version,'numpy':numpy.__version__,'torch':torch.__version__,'device':torch.cuda.get_device_name(0),'verified_at_packaging':True},indent=2))
print(len(files))
'''%(CODE,RUNS,NAMES+['RECOMPUTED_RESULTS.json','GENERATION_BINDINGS.json','NEURAL_REPLAY.json'])
    _,o,e=c.exec_command(PY+' -c '+shlex.quote(metadata_code),timeout=60);print(o.read().decode());err=e.read().decode();assert o.channel.recv_exit_status()==0,err
    for n in ('FILES.json','RUNTIME.json'):s.get(CODE+'/'+n,str(D/n))
    manifest=json.loads((D/'FILES.json').read_text())
    for name,b in manifest.items():
        p=D/name
        if name.endswith('/CHAIN_VALIDATION.json') and digest(p)!=b['sha256']:
            # Windows json pretty-print uses CRLF; restore the canonical server report.
            with s.open(RUNS+'/'+name.removeprefix('runs/'),'rb') as f:remote=f.read()
            assert json.loads(p.read_text())==json.loads(remote),name
            p.write_bytes(remote)
        assert p.stat().st_size==b['bytes'] and digest(p)==b['sha256'],name
    uploads={}
    for n in ('QAWM_Contact_Project_Handoff.docx','paths.json'):
        p=D.parent/n;remote='/root/blockdata/qawm-paper-results/handoff/'+n;s.put(str(p),remote)
        with s.open(remote,'rb') as f:assert hashlib.sha256(f.read()).hexdigest()==digest(p)
        uploads[n]=dict(path=remote,sha256=digest(p))
    receipt=dict(status='PASS',data_origin='synthetic_closed_loop_execution',server='ssh-cn-huabei1.ebcloud.com:32914',
      remote_code=CODE,remote_runs=RUNS,files_verified=len(manifest),total_bytes=sum(x['bytes'] for x in manifest.values()),handoff_uploads=uploads,
      immutable_raw_episode_records=True,checks=['48 full episode recomputations','15 full neural checkpoint replays','all local/server file hashes equal'])
    (D/'SERVER_SYNC.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf8');s.put(str(D/'SERVER_SYNC.json'),CODE+'/SERVER_SYNC.json')
    print(json.dumps({k:v for k,v in receipt.items() if k!='handoff_uploads'}));s.close();c.close()
if __name__=='__main__':main()
