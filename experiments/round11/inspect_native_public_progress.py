"""Read a completed native RGB prefix without private state or action updates."""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly'
R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/native-v30-public-progress-v1'

WORKER=r'''from pathlib import Path
import hashlib,json,sys,os,time,traceback
ROOT=Path(__file__).resolve().parent
binding=json.loads((ROOT/'INPUTS.json').read_text());trial=Path(binding['trial'])
plan=json.loads((trial/'plan.json').read_text())
sys.path[:0]=[plan['package']['path'],plan['model_source']['path'],plan['runtime']['path'],plan['framework']['path']]
import torch
torch.set_num_threads(1)
from full_model import restore_full_model
from Mini.contact_physics_v1.native_model.contracts import PublicObservation
from temporal_rgb_keypoint_candidate import install as tracking
from pixel_likelihood_goal_plane_candidate import install as goal_plane
state=dict(phase='read_only_completed_public_prefix',pid=os.getpid(),optimizer_updates=0,executed_actions=0,
    GPU_used=False,simulator_truth_used=False,episode_split='development',never_training_authorized=True,
    formal_Task2_SR=None,rows=[])
def save(**values):
 state.update(values,epoch=time.time());p=ROOT/'status.pending';p.write_text(json.dumps(state,indent=2));p.replace(ROOT/'status.json')
save()
try:
 path=Path(plan['checkpoint']['path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==plan['checkpoint']['sha256']
 payload=torch.load(path,map_location='cpu',weights_only=True)
 model=restore_full_model(payload,runtime_path=plan['runtime']['path'],runtime_sha256=plan['runtime']['sha256'],device='cpu',backend='tensor').eval()
 tracking(model);goal_plane(model);previous=None;rows=[]
 with torch.inference_mode():
  for item in binding['completed_public_frames']:
   path=Path(item['path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
   observation=PublicObservation.from_dict(torch.load(path,map_location='cpu',weights_only=True),512)
   previous=model.observe(observation,previous,initial_velocity_is_known_zero=(item['frame']==0))
   x=previous.physical;center=x.finger_tip_m.mean(1)
   row=dict(frame=item['frame'],geometry_valid=previous.geometry_valid.tolist(),velocity_valid=previous.velocity_valid.tolist(),
    estimated_object_position_m=x.object_position_m.tolist(),estimated_goal_position_m=previous.goal_position_m.tolist(),
    public_finger_tip_m=x.finger_tip_m.tolist(),public_gripper_center_m=center.tolist(),
    object_goal_distance_um=((x.object_position_m-previous.goal_position_m).norm(dim=-1)*1e6).tolist(),
    tool_object_distance_um=((center-x.object_position_m).norm(dim=-1)*1e6).tolist(),
    aperture_um=(x.gripper_aperture_m*1e6).tolist() if hasattr(x,'gripper_aperture_m') else None,
    contact_probability=previous.contact_probability.tolist() if hasattr(previous,'contact_probability') else None)
   rows.append(row);save(rows=rows)
 save(phase='complete',rows=rows,frames=len(rows),checkpoint_sha256=plan['checkpoint']['sha256'],
    actual_checkpoint_updates=payload['resume']['phase_updates'],
    estimated_progress_only_not_privileged_accuracy_or_success=True)
except BaseException as error:save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
'''

def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        code=r'''from pathlib import Path
import json,hashlib
D=Path(%r);trial=D.parent/'intermediate-M0-H5-complete-native-v30-contact-reference-QA';root=trial/'seed202610902'
status=json.loads((root/'status.json').read_text());assert status['executed_controls']>=24
if D.exists():raise RuntimeError('Preserve existing public progress readout')
D.mkdir()
frames=[]
for i in range(25):
 p=root/('public-observation-%%03d.pt'%%i);frames.append(dict(frame=i,path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
value=dict(trial=str(trial),completed_public_frames=frames,only_completed_controls_used=True,
 physical_diagnostics_loaded=False,optimizer_updates=0,executed_actions=0)
(D/'INPUTS.json').write_text(json.dumps(value,indent=2));print('prepared')
'''%D
        execute(c,'python3 -c '+shlex.quote(code))
        compile(WORKER,'read_public_progress.py','exec')
        with s.open(D+'/read_public_progress.py','w') as f:f.write(WORKER)
        with s.open(D+'/SOURCE_MANIFEST.json','w') as f:f.write(json.dumps(dict(files={'read_public_progress.py':hashlib.sha256(WORKER.encode()).hexdigest()}),indent=2))
        code="from pathlib import Path;import subprocess,json,os;D=Path(%r);p=subprocess.Popen([%r,'-u',str(D/'read_public_progress.py')],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=(D/'read.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);v=dict(pid=p.pid,root=str(D));(D/'DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%(D,P+'/envs/isaac-glibc235/bin/python')
        result=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
        (HERE/'NATIVE_PUBLIC_PROGRESS_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result))
    finally:s.close();c.close()

if __name__=='__main__':main()
