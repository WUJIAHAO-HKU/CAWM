from pathlib import Path
import json
from transfer_public_targets import connection,read
H=Path(__file__).resolve().parent;G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 out={}
 for version in ([int(x) for x in __import__('sys').argv[1:]] or [26,27,28]):
  prefix='GRASP_LONG_SEGMENT_V'+str(version)
  status=read(s,G+'/'+prefix+'_STATUS.json');data=read(s,G+'/'+prefix+'.json')
  (H/(prefix+'_LATEST.json')).write_text(json.dumps(data,indent=2),encoding='utf-8')
  records=[]
  for i,v in enumerate(data['controls']):
   records.append(dict(i=i,action=v['action'],gaps_um=[[y*1e6 for y in x] for x in v['after_gaps_m']],
    q_um=[[y*1e6 for y in x] for x in v['finger_q_m']],position_um=[[y*1e6 for y in x] for x in v['after_position_m']],
    dt_s=v['contact_solution']['dt_s'],joint_impulse=v['contact_solution'].get('drive_j'),baseline=v['audit'].get('baseline')))
  out[str(version)]=dict(status=status,records=records[-5:])
 print(json.dumps(out))
finally:s.close();c.close()
