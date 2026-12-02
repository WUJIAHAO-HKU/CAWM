"""Read-only CPU perception replay of the failed native DEVELOPMENT frame."""
from pathlib import Path
import sys,json,time,hashlib
import torch

root=Path(sys.argv[1]);plan=json.loads((root/'plan.json').read_text())
sys.path[:0]=[plan[k]['path'] for k in ['model_source','runtime','framework']]
torch.set_num_threads(2)
from full_model import restore_full_model,_keypoint_pixels,_triangulate
from Mini.contact_physics_v1.native_model.contracts import PublicObservation

payload=torch.load(plan['checkpoint']['path'],map_location='cpu',weights_only=True)
model=restore_full_model(payload,runtime_path=plan['runtime']['path'],
    runtime_sha256=plan['runtime']['sha256'],device='cpu',backend='tensor').eval()
raw=torch.load(root/'seed202610901/public-observation-000.pt',map_location='cpu',weights_only=True)
o=PublicObservation.from_dict(raw,model.cfg.image_size)
def serial(x):
    if torch.is_tensor(x):return x.detach().cpu().tolist()
    if isinstance(x,dict):return {k:serial(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [serial(v) for v in x]
    return x
with torch.no_grad():
    visual,heatmap,spatial=model.vision.encode(o.rgb)
    pixel,_=_keypoint_pixels(heatmap,model.cfg.image_size)
    confidence=model.visibility_head(visual).sigmoid()
    point,ray,diag=_triangulate(pixel,o.intrinsic,o.camera_to_world,return_diagnostics=True)
    belief=model.observe(o,initial_velocity_is_known_zero=True)
report=dict(phase='complete_CPU_native_perception_replay',scope='Inspected development frame; never training-authorized',
    raw_RGB_dtype=str(raw['rgb'].dtype),raw_RGB_shape=list(raw['rgb'].shape),
    raw_RGB_range=[float(raw['rgb'].min()),float(raw['rgb'].max())],
    observation_RGB_dtype=str(o.rgb.dtype),observation_RGB_range=[float(o.rgb.min()),float(o.rgb.max())],
    pixels=serial(pixel),per_view_confidence=serial(confidence),triangulated_point_m=serial(point),
    triangulation=serial(diag),geometry_valid=serial(belief.geometry_valid),
    object_confidence=serial(belief.object_confidence),goal_confidence=serial(belief.goal_confidence),
    goal_audit=serial(model.last_goal_observation_audit),velocity_audit=serial(model.last_object_velocity_audit),
    intrinsic=serial(o.intrinsic),camera_to_world=serial(o.camera_to_world),
    physical_object_position_m=serial(belief.physical.object_position_m),goal_position_m=serial(belief.goal_position_m),
    checkpoint_sha256=plan['checkpoint']['sha256'],optimizer_updates=0,formal_SR=None,epoch=time.time())
out=root/'native-perception-replay';out.mkdir(exist_ok=False)
(out/'REPORT.json').write_text(json.dumps(report,indent=2))
from PIL import Image
for i,name in enumerate(['fixed','wrist']):
    rgb=raw['rgb'][0,i].permute(1,2,0)
    if rgb.dtype!=torch.uint8:
        if float(rgb.max())>1:raise ValueError('Unknown native nonuint8 RGB scale')
        rgb=(rgb*255).round().to(torch.uint8)
    Image.fromarray(rgb.numpy()).save(out/(name+'.png'))
print(json.dumps(report,indent=2))
