import json
from pathlib import Path
from transfer_public_targets import connection
L=Path(__file__).resolve().parent/'visualization-source-v128';c=connection('219.223.181.7',25118)
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
try:
 s=c.open_sftp()
 with s.open(S+'/jobs/M0-public-stop-v126-development-H10/plan.json') as f:p=json.load(f)
 for key,name in [('planner','active_planner.py')]:s.get(p[key]['path'],str(L/name))
 root=S+'/package-public-stop-v126'
 for name in ('formal_mppi.py','return_scale_mppi.py','feasible_mppi_backtracking.py','visual-task-formal-mppi.py','infeasible_prefix_pruning_v1.py'):
  s.get(root+'/'+name,str(L/name))
 s.get(p['model_source']['path']+'/full_model.py',str(L/'full_model.py'))
 s.get(p['native_bridge']['path'],str(L/'native_bridge.py'))
 print('fetched')
finally:c.close()
