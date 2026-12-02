"""Freeze the predefined H5 completion milestone and replay public DEV RGB.

This is inference on a retained failed development episode, with no parameter
updates, privileged targets, tolerance changes, or checkpoint search.
"""
import hashlib
import json
from pathlib import Path
import shlex
import sys

from transfer_public_targets import connection, mkdir
from transfer_completed_native import execute

HERE = Path(__file__).resolve().parent
B = '/opt/qawm-contact'
T = B+'/round11/matched-contact-campaign-v5-visual-reference'
P = '/opt/data/private/qawm_assembly'
R = P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D = R+'/H5-complete-visual-replay-v1'

REPLAY = r'''from pathlib import Path
import sys,json,hashlib,time
ROOT=Path(__file__).resolve().parent
trial=ROOT.parent/'intermediate-M0-H5-native-v23-r2-memory-safe'
plan=json.loads((trial/'plan.json').read_text())
sys.path[:0]=[str(trial/'package'),plan['model_source']['path'],plan['runtime']['path'],plan['framework']['path']]
import torch
torch.set_num_threads(2)
from full_model import restore_full_model,_keypoint_pixels
from pixel_geometry import triangulate_pixels
from Mini.contact_physics_v1.native_model.contracts import PublicObservation
from pixel_likelihood_goal_plane_candidate import install
import goal_plane
checkpoint=ROOT/'checkpoint.pt';payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
expected=dict(grounding=5000,H1=100,H5=100,H10=0)
assert payload['resume']['phase_updates']==expected
model=restore_full_model(payload,runtime_path=plan['runtime']['path'],runtime_sha256=plan['runtime']['sha256'],device='cpu',backend='tensor').eval()
install(model)
rows=[]
for path in sorted((trial/'seed202610901').glob('public-observation-*.pt')):
 raw=torch.load(path,map_location='cpu',weights_only=True);o=PublicObservation.from_dict(raw,512)
 with torch.inference_mode():
  visual,heatmap,_=model.vision.encode(o.rgb);pixels,_=_keypoint_pixels(heatmap,512)
  visible=model.visibility_head(visual).sigmoid()
  point,ray,diag=triangulate_pixels(pixels,o.intrinsic,o.camera_to_world,return_diagnostics=True)
  _,gv,_,ga=goal_plane.goal_plane_measurement(pixels[:,:,1],visible[:,:,1],o.intrinsic,o.camera_to_world,o.support_plane_z_m)
  fresh=diag['valid'][:,0:1]&(visible[:,:,0].amin(1,keepdim=True)>=model.cfg.geometry_confidence_gate)
  row=dict(frame=int(path.stem.rsplit('-',1)[-1]),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
   object_fresh_valid=fresh.tolist(),goal_fresh_valid=gv.tolist(),visibility_probability=visible.tolist(),
   pixel_coordinates=pixels.tolist(),estimated_object_position_m=point[:,0].tolist(),
   object_reprojection_px=diag['per_view_reprojection_px'][:,:,0].tolist(),goal_reprojection_px=ga['reprojection_px'].tolist())
  rows.append(row);print(json.dumps(row),flush=True)
 result=dict(phase='replaying_fixed_H5_completion_milestone',rows=rows,actual_training_counts=expected,
  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),additional_training_updates=0,
  simulator_truth_used=False,scope='retained development failure, not independent formal evaluation')
 (ROOT/'RESULT.json').write_text(json.dumps(result,indent=2))
result.update(phase='complete',object_fresh_valid_frames=sum(bool(r['object_fresh_valid'][0][0]) for r in rows),
 total_frames=len(rows),no_thresholds_changed=True)
(ROOT/'RESULT.json').write_text(json.dumps(result,indent=2))
'''


def main():
    source=connection('10.103.9.37',50791)
    target=connection('219.223.181.7',25118)
    a=source.open_sftp();b=target.open_sftp()
    try:
        freeze=r'''from pathlib import Path
import os,json,hashlib,torch
T=Path(%r);D=T/'exports/M0-H5-complete-development-v1';D.mkdir(parents=True,exist_ok=True)
src=T/'runs/M0/seed0/H5/checkpoint.pt';dst=D/'checkpoint.pt'
if not dst.exists():os.link(src,dst)
x=torch.load(dst,map_location='cpu',weights_only=True)
assert x['resume']['phase_updates']==dict(grounding=5000,H1=100,H5=100,H10=0)
assert int(x['state_dict']['world_optimizer_steps'])==200
assert x['training_protocol'].get('variant_id','M0')=='M0'
v=dict(path=str(dst),sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),phase_updates=x['resume']['phase_updates'],
 checkpoint_selection='fixed H5 completion milestone, not selected using replay outcomes',formal_complete=False)
(D/'EXPORT.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''%T
        frozen=json.loads(execute(source,B+'/envs/train/bin/python -c '+shlex.quote(freeze),timeout=60))
        try:b.stat(D)
        except IOError:mkdir(b,D)
        else:raise RuntimeError('Preserve existing replay artifacts')
        h=hashlib.sha256()
        with a.open(frozen['path'],'rb') as inp,b.open(D+'/checkpoint.pt.pending','wb') as out:
            out.set_pipelined(True)
            while True:
                block=inp.read(1024*1024)
                if not block:break
                h.update(block);out.write(block)
        if h.hexdigest()!=frozen['sha256']:raise RuntimeError('Frozen source bytes changed')
        b.posix_rename(D+'/checkpoint.pt.pending',D+'/checkpoint.pt')
        compile(REPLAY,'replay_fixed_H5.py','exec')
        with b.open(D+'/replay_fixed_H5.py','w') as out:out.write(REPLAY)
        with b.open(D+'/INPUT_BINDING.json','w') as out:out.write(json.dumps(frozen,indent=2))
        launch=r'''import pathlib,hashlib,subprocess,json,os
D=pathlib.Path(%r);expected=%r
assert hashlib.sha256((D/'checkpoint.pt').read_bytes()).hexdigest()==expected
env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
p=subprocess.Popen([%r,'-u',str(D/'replay_fixed_H5.py')],env=env,stdout=(D/'replay.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,root=str(D),checkpoint_sha256=expected,scope='CPU visual inference only')
(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''%(D,frozen['sha256'],P+'/envs/isaac-glibc235/bin/python')
        deployment=json.loads(execute(target,'python3 -c '+shlex.quote(launch)))
        (HERE/'H5_COMPLETE_VISUAL_REPLAY_DEPLOY.json').write_text(json.dumps(deployment,indent=2),encoding='utf-8')
        print(json.dumps(deployment))
    finally:
        a.close();b.close();source.close();target.close()


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
