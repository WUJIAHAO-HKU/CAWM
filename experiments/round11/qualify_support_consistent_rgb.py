"""Replay actual current RGB with a prospective feasible-measurement filter."""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly'
R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/support-consistent-RGB-v1'

WORKER=r'''from pathlib import Path
import hashlib,json,sys,traceback,os,time
D=Path(__file__).resolve().parent;R=D.parent
trial=R/'intermediate-M0-H5-complete-native-v31-visual-task-score';plan=json.loads((trial/'plan.json').read_text())
sys.path[:0]=[str(D),plan['package']['path'],plan['model_source']['path'],plan['runtime']['path'],plan['framework']['path']]
import torch
torch.set_num_threads(1)
from full_model import restore_full_model
from Mini.contact_physics_v1.native_model.contracts import PublicObservation
from temporal_rgb_keypoint_candidate import install as tracking
from pixel_likelihood_goal_plane_candidate import install as goal_plane
from support_consistent_rgb_geometry_v1 import install
inputs=json.loads((R/'native-v31-public-progress-v1/INPUTS.json').read_text())
state=dict(phase='replay_current_RGB_measurement_constraint',pid=os.getpid(),optimizer_updates=0,executed_actions=0,
 GPU_used=False,private_simulator_pose_or_contact_labels_used=False,formal_Task2_SR=None,rows=[])
def save(**values):
 state.update(values,epoch=time.time());p=D/'status.pending';p.write_text(json.dumps(state,indent=2));p.replace(D/'status.json')
save()
try:
 payload=torch.load(plan['checkpoint']['path'],map_location='cpu',weights_only=True)
 assert hashlib.sha256(Path(plan['checkpoint']['path']).read_bytes()).hexdigest()==plan['checkpoint']['sha256']
 model=restore_full_model(payload,runtime_path=plan['runtime']['path'],runtime_sha256=plan['runtime']['sha256'],device='cpu',backend='tensor').eval()
 tracking(model);goal_plane(model);receipt=install(model);previous=None
 before={k:v.detach().clone() for k,v in model.named_parameters()};rows=[]
 with torch.no_grad():
  for item in inputs['completed_public_frames']:
   path=Path(item['path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
   o=PublicObservation.from_dict(torch.load(path,map_location='cpu',weights_only=True),512)
   previous=model.observe(o,previous,initial_velocity_is_known_zero=item['frame']==0)
   audit=receipt['records'][-1];physical=previous.physical
   rows.append(dict(frame=item['frame'],geometry_valid=previous.geometry_valid.tolist(),velocity_valid=previous.velocity_valid.tolist(),
    estimated_object_position_m=physical.object_position_m.tolist(),estimated_velocity_m_s=physical.object_velocity_m_s.tolist(),
    support_lower_bound_margin_m=(physical.object_position_m[:,2]-o.support_plane_z_m[:,0]-model.cfg.cube_half_side_m).tolist(),
    tool_object_distance_um=((physical.finger_tip_m.mean(1)-physical.object_position_m).norm(dim=-1)*1e6).tolist(),audit=audit))
   save(rows=rows)
 assert all(torch.equal(before[n],p) for n,p in model.named_parameters())
 assert len(rows)==13
 original=json.loads((R/'native-v31-public-progress-v1/status.json').read_text())['rows']
 assert all(x['geometry_valid']==y['geometry_valid'] and x['velocity_valid']==y['velocity_valid'] for x,y in zip(rows,original))
 applied=[r for r in rows if r['audit']['current_RGB_correction_applied'][0]]
 assert applied,'The proposed constraint was never accepted on actual RGB'
 assert all(min(r['support_lower_bound_margin_m'])>=-1e-10 for r in applied)
 assert all(max(r['audit']['constrained_reprojection_error_px'][0])<=3 for r in applied)
 save(phase='actual_public_RGB_constraint_replay_complete',frames=len(rows),accepted_current_measurements=len(applied),
    checkpoint_sha256=plan['checkpoint']['sha256'],actual_checkpoint_updates=payload['resume']['phase_updates'],
    full_neural_parameters=sum(p.numel() for p in model.parameters()),thresholds_or_visibility_flags_overridden=False,
    improvement_in_true_pose_accuracy_or_task_success_claimed=False,source_sha256=receipt['source_sha256'])
except BaseException as error:save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
'''

def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        try:s.stat(D)
        except IOError:mkdir(s,D)
        else:raise RuntimeError('Preserve existing RGB constraint replay')
        files={}
        for name,raw in [('support_consistent_rgb_geometry_v1.py',(HERE/'support_consistent_rgb_geometry_v1.py').read_bytes()),('replay_constraint.py',WORKER.encode())]:
            compile(raw,name,'exec')
            with s.open(D+'/'+name,'wb') as f:f.write(raw)
            files[name]=hashlib.sha256(raw).hexdigest()
        with s.open(D+'/SOURCE_MANIFEST.json','w') as f:f.write(json.dumps(dict(files=files),indent=2))
        code="from pathlib import Path;import subprocess,json,os;D=Path(%r);p=subprocess.Popen([%r,'-u',str(D/'replay_constraint.py')],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=(D/'replay.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);v=dict(pid=p.pid,root=str(D));(D/'DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%(D,P+'/envs/isaac-glibc235/bin/python')
        result=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
        (HERE/'SUPPORT_CONSISTENT_RGB_REPLAY_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
    finally:s.close();c.close()

if __name__=='__main__':main()
