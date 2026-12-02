"""CPU offline orientation audit; private references never enter the actor/fit."""
from pathlib import Path
import sys,json,time,math,traceback
import numpy as np,torch
from scipy.spatial.transform import Rotation
torch.set_num_threads(1)
F=Path(__file__).parent;S=F.parent
sys.path.insert(0,str(S/'package-transport-contactgate-v142'))
from public_rgb_pose_fit_v126 import fit_cube_pose,PoseFitConfig,quotient_rotation_distance
E=S/'jobs/M0-transport-contactgate-v142-development-H10/seed2026112101'
def matrix(q):
 q=np.asarray(q);return Rotation.from_quat(np.r_[q[1:],q[0]]).as_matrix()
rows=[]
for frame in [28,32,34,35,36,37]:
 model=torch.load(E/'model-visualization'/('model-%03d.pt'%frame),map_location='cpu',weights_only=True)
 physical=model['belief']['physical'];estimated_q=physical['object_quaternion_wxyz'][0].numpy()
 # Reference read only AFTER the learned inference was already saved; the fit
 # below accepts only public RGB, optical calibration and known object size.
 private=json.loads((E/'native/2026112101'/('private-control-%03d.json'%frame)).read_text())
 actual=matrix(private['object_quaternion_wxyz']);estimated=matrix(estimated_q)
 row=dict(control=frame,learned_pose_error_deg=math.degrees(quotient_rotation_distance(estimated,actual)),
  estimated_quaternion_wxyz=estimated_q.tolist(),estimated_omega_rad_s=physical['object_angular_velocity_rad_s'][0].tolist(),
  reference_quaternion_wxyz=private['object_quaternion_wxyz'],
  reference_instantaneous_omega_rad_s=private['object_angular_velocity_rad_s'],
  instantaneous_reference_velocity_not_equal_to_RGB_interval_velocity=True)
 if frame in [32,35,37]:
  public=torch.load(E/('public-observation-%03d.pt'%frame),map_location='cpu',weights_only=True)
  arrays=public['rgb'][0].numpy().transpose(0,2,3,1)
  images=dict(zip(('fixed_detail','wrist'),arrays))
  started=time.perf_counter()
  fitted=fit_cube_pose(images,public['intrinsic'][0].numpy(),public['camera_to_world'][0].numpy(),50e-6,
   config=PoseFitConfig(starts=4,max_nfev=50,minimum_convexity=.65,minimum_pixels=48,maximum_aspect=3.5,minimum_visible_corners=3),previous_rotation=estimated)
  row['fit_wall_s']=time.perf_counter()-started
  row['RGB_only_fit_accepted']=bool(fitted['accepted'])
  row['RGB_fit_metrics']=fitted.get('metrics',{})
  row['RGB_fit_rejection']=fitted.get('reason')
  if fitted['accepted']:
   row['RGB_refined_pose_error_deg']=math.degrees(quotient_rotation_distance(fitted['rotation_matrix'],actual))
 rows.append(row)
 out=dict(epoch=time.time(),scope='Offline diagnosis; native task unmodified; private reference used only to score saved public estimates',
  rows=rows,actor_inputs_or_actions_modified=False,formal_SR=None)
 (F/'DENSE_RGB_ORIENTATION_CANDIDATE.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out))
