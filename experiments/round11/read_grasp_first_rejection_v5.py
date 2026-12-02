from pathlib import Path
import json
from transfer_public_targets import connection,read
H=Path(__file__).resolve().parent
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 out={'status':read(s,G+'/FIRST_GRASP_REJECTION_STATUS.json')}
 value=read(s,G+'/FIRST_GRASP_REJECTION.json');(H/'FIRST_GRASP_REJECTION_LATEST.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
 out['input']=value.get('input');out['tests']=[]
 for row in value.get('tests',[]):
  v={k:x for k,x in row.items() if k!='audits'};v['audits']={k:x for k,x in row.get('audits',{}).items() if k!='last_contact_solution_live'}
  out['tests'].append(v)
 print(json.dumps(out))
finally:s.close();c.close()
