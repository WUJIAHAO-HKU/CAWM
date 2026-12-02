"""Repair an offline replay's variable typo in a new immutable QA folder."""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    old=R+'/native-v26-visual-replay-v1';new=R+'/native-v26-visual-replay-v2'
    try:s.stat(new)
    except IOError:mkdir(s,new)
    else:raise RuntimeError('Keep previous replay intact')
    files={}
    for name in ['replay_v26.py','temporal_rgb_keypoint_candidate.py']:
        raw=s.open(old+'/'+name,'rb').read()
        if name=='replay_v26.py':
            raw=raw.replace(b'goal_plane_measurement(pixels[:,:,1]',b'goal_plane_measurement(pixel[:,:,1]')
            assert b'goal_plane_measurement(pixel[:,:,1]' in raw
        compile(raw,name,'exec')
        with s.open(new+'/'+name,'wb') as f:f.write(raw)
        files[name]=hashlib.sha256(raw).hexdigest()
    with s.open(new+'/SOURCE_MANIFEST.json','w') as f:f.write(json.dumps(dict(files=files,updates=0,scope='CPU offline RGB only; typo repair, original attempt preserved'),indent=2))
    code="from pathlib import Path;import subprocess,json,os;D=Path(%r);p=subprocess.Popen([%r,'-u',str(D/'replay_v26.py')],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=(D/'replay.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);v=dict(pid=p.pid,root=str(D));(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%(new,'/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python')
    out=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
    (HERE/'V26_VISUAL_REPLAY_V2_DEPLOY.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(out))
finally:s.close();c.close()
