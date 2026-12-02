"""Read actual development failures and training/QA ownership; no mutations."""
import concurrent.futures
import json
from pathlib import Path
import shlex
from transfer_public_targets import connection, read
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
B='/opt/qawm-contact'
T=B+'/round11/matched-contact-campaign-v5-visual-reference'

def fetch(host,port,kind):
    c=connection(host,port);s=c.open_sftp()
    try:
        if kind=='native':
            root=R+'/native-v26-visual-replay-v2'
            replay=read(s,root+'/RESULT.json')
            (HERE/'NATIVE_V26_VISUAL_REPLAY_V1.json').write_text(json.dumps(replay,indent=2),encoding='utf-8')
            code=r'''from pathlib import Path
import json,statistics
R=Path(%r);D=R/'intermediate-M0-H5-complete-native-v26-feasible-MPPI'
read=lambda p:json.loads(p.read_text()) if p.exists() else None
print(json.dumps(dict(owner=read(D/'OWNER.json'),status=read(D/'seed202610902/status.json'),
 numerical=read(R/'adaptive-predictor-H5-complete-v3-extended/status.json'))))
'''%R
            out=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30))
            (HERE/'NATIVE_V26_ACTUAL_STATUS.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
            print('NATIVE',json.dumps({k:out[k] for k in ['owner','status']}))
            print('REPLAY',json.dumps(dict(phase=replay['phase'],frames=replay.get('frames'),valid=replay.get('fresh_valid_frames'),tail=replay.get('rows',[])[-2:])))
        else:
            code=r'''from pathlib import Path
import json,subprocess
B=Path(%r);T=Path(%r);D=B/'round11/selected-normal-adjoint-full-B4-v1'
read=lambda p:json.loads(p.read_text()) if p.exists() else None
v=dict(adjoint_owner=read(D/'OWNER.json'),admission=read(D/'FULL_B4_ADMISSION.json'),
 reference=read(D/'reference/status.json'),candidate=read(D/'candidate/status.json'),
 training={role:read(T/'runs'/role/'seed0/H10/status.json') for role in ['M0','A2']},QAT=read(T/'operations/QAT-owner-status.json'))
for name in ['adjoint_owner','admission','reference','candidate','QAT']:
 if isinstance(v[name],dict):v[name]={k:x for k,x in v[name].items() if k not in ['command','binding','training_protocol']}
v['GPU']=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader'],text=True)
print(json.dumps(v))
'''%(B,T)
            out=json.loads(execute(c,B+'/envs/train/bin/python -c '+shlex.quote(code),timeout=40))
            (HERE/'CURRENT_ADJOINT_AND_TRAINING.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
            brief={k:v for k,v in out.items() if k!='training'}
            brief['training']={role:{k:v.get(k) for k in ['phase','pid','elapsed_s','phase_updates']} for role,v in out['training'].items()}
            print('A100',json.dumps(brief))
    finally:s.close();c.close()

if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        futures=[pool.submit(fetch,'219.223.181.7',25118,'native'),pool.submit(fetch,'10.103.9.37',50791,'a100')]
        for f in futures:f.result()
