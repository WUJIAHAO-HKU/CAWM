from pathlib import Path
import json
from transfer_public_targets import connection,read
H=Path(__file__).resolve().parent
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 out={'status':read(s,G+'/RGB_FIT_PHYSICS_CF_STATUS.json')};v=read(s,G+'/RGB_FIT_PHYSICS_CF.json')
 (H/'RGB_FIT_PHYSICS_CF_LATEST.json').write_text(json.dumps(v,indent=2),encoding='utf-8')
 out.update({k:v.get(k) for k in ['RGB_target_fits','state_comparison','CAD_gaps_m']})
 out['tests']=[{k:x for k,x in row.items() if k!='first_microsteps'} for row in v.get('tests',[])]
 print(json.dumps(out))
finally:s.close();c.close()
