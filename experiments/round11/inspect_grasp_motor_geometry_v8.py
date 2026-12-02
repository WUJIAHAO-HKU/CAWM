from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118)
try:
 code=r'''from pathlib import Path
import json,torch
torch.set_num_threads(1)
G=Path(__G__)
f=G/'TRAIN_GRASP20_PUBLIC_BELIEF.pt'
print(json.dumps(dict(status=json.loads((G/'POSE_REPAIR_V8_STATUS.json').read_text()),fixture_exists=f.exists())))
if f.exists():
 v=torch.load(f,map_location='cpu',weights_only=True);p=v['physical'];r=v['raw_observation']
 keys=['finger_joint_position_m','finger_tip_m','commanded_aperture_m','hand_position_m']
 print(json.dumps(dict(physical={k:p.get(k).tolist() if torch.is_tensor(p.get(k)) else None for k in keys},
   public={k:r.get(k).tolist() if torch.is_tensor(r.get(k)) else None for k in keys},
   tip_spacing_m=(p['finger_tip_m'][:,1]-p['finger_tip_m'][:,0]).norm(dim=-1).tolist(),
   joint_command_error_m=(p['finger_joint_position_m']-.5*p['commanded_aperture_m']).tolist())))
'''.replace('__G__',repr(G))
 out=execute(c,'/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python -c '+shlex.quote(code),timeout=40)
 (H/'GRASP_MOTOR_GEOMETRY_V8.jsonl').write_text(out,encoding='utf-8');print(out)
finally:c.close()
