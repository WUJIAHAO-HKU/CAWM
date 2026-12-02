import json
from pathlib import Path
from transfer_public_targets import connection
L=Path(__file__).resolve().parent
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
c=connection('219.223.181.7',25118)
try:
 s=c.open_sftp();p=S+'/package-public-stop-v126'
 out=L/'visualization-source-v128';out.mkdir(exist_ok=True)
 for name in ('diagnostic_policy.py','mppi.py','model.py','contact_graph.py','rollout.py','public_rgb_geometry_v126.py'):
  try:s.get(p+'/'+name,str(out/name));print(name)
  except IOError:pass
 with s.open(S+'/jobs/M0-public-stop-v126-development-H10/plan.json') as f:plan=json.load(f)
 for key in ('native_bridge','source'):
  if isinstance(plan.get(key),dict):print(key,plan[key])
 print('package_files',s.listdir(p))
finally:c.close()
