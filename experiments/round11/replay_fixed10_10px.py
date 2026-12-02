from pathlib import Path
import json,shlex
from replay_fixed10_first_frame import CODE
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
OLD='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v1'
NEW=OLD.replace('-v1','-v2-reprojection10px')
c=connection('219.223.181.7',25118)
try:
 for job in ['M0-H1-U10','A2-H1-U10']:
  code=CODE.replace(repr(OLD),repr(NEW)).replace("p=job/('seed'+str(seed))/'public-observation-000.pt'",
   "p=Path("+repr(OLD)+")/'jobs'/JOB/('seed'+str(seed))/'public-observation-000.pt'")
  code=code.replace("  visibility=policy.model.visibility_head(visual).sigmoid()", """  visibility=policy.model.visibility_head(visual).sigmoid()
  old_point,_,old_diag=full_model._triangulate(pixel,o.intrinsic,o.camera_to_world,max_reprojection_px=3.,return_diagnostics=True)
  assert torch.equal(point,old_point),'Changing acceptance must not alter the coordinate solver'
  assert torch.equal(diag['depth_m'],old_diag['depth_m']) and torch.equal(diag['parallax_deg'],old_diag['parallax_deg'])
  bad=pixel.clone();bad[:,:,0,0]=float('nan')
  try:
   rejected=not bool(full_model._triangulate(bad,o.intrinsic,o.camera_to_world,return_diagnostics=True)[2]['valid'][:,0].any())
  except RuntimeError:rejected=True
  assert rejected,'Nonfinite coordinates must not become usable geometry'
  cameras=o.camera_to_world
  away=cameras[:,:,:3,3].mean(1)-.01*torch.nn.functional.normalize(cameras[:,:,:3,2].mean(1),dim=-1)
  local=torch.einsum('bvji,bvj->bvi',cameras[:,:,:3,:3],away[:,None]-cameras[:,:,:3,3])
  assert (local[...,2]<0).all()
  homogeneous=torch.einsum('bvij,bvj->bvi',o.intrinsic,local)
  behind=pixel.clone();behind[:,:,0]=homogeneous[...,:2]/homogeneous[...,2:3]
  assert not bool(full_model._triangulate(behind,o.intrinsic,cameras,return_diagnostics=True)[2]['valid'][:,0].any())
""",1)
  code=code.replace('JOB',repr(job));compile(code,'replay10px.py','exec')
  output=execute(c,"env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python -c "+shlex.quote(code),timeout=60)
  v=json.loads(output.strip().splitlines()[-1]);(H/('FIXED10_10PX_'+job+'_RGB_AUDIT.json')).write_text(json.dumps(v,indent=2),encoding='utf-8')
  print(json.dumps(dict(job=job,rows=[{k:r.get(k) for k in ['seed','geometry_valid','velocity_valid','object_confidence','goal_confidence','contact_RGB','raw_triangulation']} for r in v['rows']])))
finally:c.close()
