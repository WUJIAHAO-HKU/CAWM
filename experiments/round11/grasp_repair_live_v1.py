from pathlib import Path
import json
from transfer_public_targets import connection,read
H=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11';G=R+'/grasp-root-cause-v1';S=R+'/fixed10-matched-evaluation-v3-measurement-tolerance'
out={}
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 for prefix in ['GRASP_REPAIR_V17','GRASP_REPAIR_V18']:
  try:
   out[prefix]=read(s,G+'/'+prefix+'_STATUS.json');data=read(s,G+'/'+prefix+'.json')
   (H/(prefix+'_LATEST.json')).write_text(json.dumps(data,indent=2),encoding='utf-8')
   out[prefix]['tests']=[{k:v for k,v in r.items() if k not in ['first_steps','first_microsteps']} for r in data.get('tests',[])]
  except OSError:pass
 try:
  out['visual_aux']=read(s,G+'/visual-pose-repair-v1/status.json');data=read(s,G+'/visual-pose-repair-v1/report.json')
  out['visual_aux']['last_updates']=data.get('updates',[])[-2:];out['visual_aux']['checkpoint']=data.get('checkpoint')
  (H/'GRASP_VISUAL_AUX_LATEST.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
 except OSError:pass
 value=read(s,S+'/EVALUATION_STATUS.json');out['native_owner']={k:v for k,v in value.items() if k not in ['results','attempt']}
finally:s.close();c.close()
c=connection('10.103.9.37',50791);s=c.open_sftp()
try:
 out['parallel_training']={}
 for variant in ['M0','A2']:
  q='/opt/qawm-contact/round11/full-task-fixed10-matched-v1/runs/'+variant+'/H5/status.json';v=read(s,q)
  out['parallel_training'][variant]={k:v.get(k) for k in ['phase','phase_updates','actual_optimizer_updates_this_block','error']}
finally:s.close();c.close()
(H/'GRASP_REPAIR_LIVE_V1.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out))
