"""Audit the existing image-only temporal box-pose fitter, no actor changes."""
from pathlib import Path
import json,sys,time,math,numpy as np,torch
from scipy.spatial.transform import Rotation
torch.set_num_threads(1)
F=Path(__file__).parent;S=F.parent
sys.path.insert(0,str(S/'package-transport-contactgate-v142'))
from native_output_io import install
install(F)
from public_rgb_geometry_v126 import RGBGeometry
from public_rgb_pose_fit_v126 import quotient_rotation_distance
E=S/'jobs/M0-transport-contactgate-v142-development-H10/seed2026112101'
geometry=RGBGeometry(50e-6);rows=[]
for frame in range(38):
 raw=torch.load(E/('public-observation-%03d.pt'%frame),map_location='cpu',weights_only=True)
 o={k:v.numpy() for k,v in raw.items()}
 started=time.perf_counter()
 try:
  p,goal,receipt=geometry.observe(o,carry=False,allow_support_plane_fallback=False)
  measured=receipt.get('measured') is True
 except Exception as error:
  receipt=dict(error=repr(error));measured=False
 row=dict(control=frame,measured=measured,fit_wall_s=time.perf_counter()-started,receipt=receipt)
 if measured and frame in [0,20,23,28,32,34,35,36,37]:
  # These private references score an ALREADY computed public-only estimate.
  # They do not initialize, fit or feed back into the geometry estimator.
  private=json.loads((E/'native/2026112101'/('private-control-%03d.json'%frame)).read_text()) if frame else None
  if private:
   q=np.asarray(private['object_quaternion_wxyz']);true=Rotation.from_quat(np.r_[q[1:],q[0]]).as_matrix()
   row['pose_error_deg']=math.degrees(quotient_rotation_distance(geometry.rotation,true))
   row['position_error_um']=float(np.linalg.norm(p-np.asarray(private['object_position_m']))*1e6)
  row['RGB_rotation_matrix']=geometry.rotation.tolist()
 rows.append(row)
 out=dict(epoch=time.time(),rows=rows,actor_unchanged=True,scope='CPU offline public-only temporal geometry estimates; independent private references only score selected saved outputs',formal_SR=None)
 p=F/'TEMPORAL_RGB_POSE.pending';p.write_text(json.dumps(out,indent=2));p.replace(F/'TEMPORAL_RGB_POSE.json')
print(json.dumps(dict(rows=len(rows),selected=[r for r in rows if 'pose_error_deg' in r])))
