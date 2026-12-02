from pathlib import Path
import json
from transfer_public_targets import connection,read
H=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 plan=read(s,R+'/fixed10-matched-evaluation-v3-measurement-tolerance/BASE_PLAN.json')
 runtime=plan['runtime']['path']
 print(json.dumps(dict(runtime=runtime)))
 for name in ['cad_contact_physics.py','load_aware_step.py','integrated_entry.py','continuous_position.py']:
  try:s.get(runtime+'/'+name,str(H/('current-'+name)));print(name)
  except OSError as e:print(str(e))
finally:s.close();c.close()
