from pathlib import Path
import json,sys
from transfer_public_targets import connection,read
H=Path(__file__).resolve().parent
N='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v2-reprojection10px'
if len(sys.argv)>1:N=N.replace('v2-reprojection10px',sys.argv[1])
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 rows=[]
 for job in ['M0-H1-U10','M0-H1-U50']:
  try:
   state=read(s,N+'/RGB_HISTORY_'+job+'_STATUS.json');data=read(s,N+'/RGB_HISTORY_'+job+'.json')
   (H/('CONTACT_RGB_HISTORY_'+N.rsplit('/',1)[-1]+'_'+job+'.json')).write_text(json.dumps(data,indent=2),encoding='utf-8')
   bad=[r for r in data['rows'] if not all(r['geometry_valid'][0]) or not all(r['velocity_valid'][0])]
   rows.append(dict(job=job,status=state,problem_frames=bad[-4:],last=data['rows'][-1:]))
  except (OSError,ValueError) as e:rows.append(dict(job=job,error=str(e)))
 print(json.dumps(rows))
finally:s.close();c.close()
