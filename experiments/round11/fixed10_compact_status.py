from pathlib import Path
import json,time
from transfer_public_targets import connection,read
H=Path(__file__).resolve().parent
summary=dict(local_read_epoch=time.time())
for host,port,kind in [('10.103.9.37',50791,'training'),('219.223.181.7',25118,'evaluation')]:
 c=connection(host,port);s=c.open_sftp()
 try:
  if kind=='training':
   D='/opt/qawm-contact/round11/full-task-fixed10-matched-v1';rows={}
   for variant in ['M0','A2','A3','A1']:
    phases={}
    for stage in ['H1','H5','H10']:
     try:
      v=read(s,D+'/runs/'+variant+'/'+stage+'/status.json')
      phases[stage]={k:v.get(k) for k in ['phase','phase_updates','complete','actual_optimizer_updates_this_block','elapsed_s','error']}
     except OSError:pass
    rows[variant]=phases or {'phase':'queued'}
   summary[kind]=rows
  else:
   D='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
   v=read(s,D+'/EVALUATION_STATUS.json');summary[kind]={k:v for k,v in v.items() if k!='results'}
   r=read(s,D+'/PAIRED_RESULTS.json')
   summary['results']=[{k:v for k,v in row.items() if k!='attempts'} for row in r['rows']]
 except Exception as e:summary[kind+'_read_error']=repr(e)
 finally:s.close();c.close()
(H/'FIXED10_COMPACT_STATUS.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary))
