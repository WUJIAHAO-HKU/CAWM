from pathlib import Path
import json
from transfer_public_targets import connection,read
H=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
S=R+'/fixed10-matched-evaluation-v3-measurement-tolerance'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 plan=read(s,S+'/jobs/M0-H10-contact-v6-U10/plan.json')
 for name in ['small_position_qp.py','continuous_position.py','contact_math_kernel.py','tiny_qp_tensors.py','contact_block_qp_solver.py','integrated_entry.py','integrated_force_profile.py']:
  try:s.get(plan['runtime']['path']+'/'+name,str(H/('repair-v7-'+name)))
  except OSError:pass
 state=read(s,S+'/EVALUATION_STATUS.json');state={k:v for k,v in state.items() if k not in ['results','attempt']}
 (H/'REPAIR_V7_REMOTE_PLAN.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
 print(json.dumps(dict(state=state,runtime=plan['runtime'],model_source=plan['model_source'])))
finally:s.close();c.close()
