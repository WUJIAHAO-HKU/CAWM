from pathlib import Path
import json,sys
from transfer_public_targets import connection,read
H=Path(__file__).resolve().parent
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 prefix=sys.argv[1] if len(sys.argv)>1 else 'POSE_REPAIR_V7'
 status=read(s,G+'/'+prefix+'_STATUS.json');data=read(s,G+'/'+prefix+'.json')
 (H/(prefix+'_LATEST.json')).write_text(json.dumps(data,indent=2),encoding='utf-8')
 print(json.dumps(dict(status=status,repairs=data.get('repairs'),tests=[{k:v for k,v in row.items() if k!='first_microsteps'} for row in data.get('tests',[])])))
finally:s.close();c.close()
