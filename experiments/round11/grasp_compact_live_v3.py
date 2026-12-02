from pathlib import Path
import json
from transfer_public_targets import connection,read
H=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
S=R+'/fixed10-matched-evaluation-v3-measurement-tolerance';G=R+'/grasp-root-cause-v1'
out={}
for host,port in [('219.223.181.7',25118),('10.103.9.37',50791)]:
 c=connection(host,port);s=c.open_sftp()
 try:
  if port==25118:
   state=read(s,S+'/EVALUATION_STATUS.json');out['evaluation']={k:v for k,v in state.items() if k not in ['results','attempt']}
   for prefix in ['SINGLE_TRAIN_TRACE','H10_OBSERVER_FIXED','SINGLE_TRAIN_PREDICTION','TOLERANCE20_TRAIN_TRACE']:
    try:
     out[prefix]=read(s,G+'/'+prefix+'_STATUS.json');data=read(s,G+'/'+prefix+'.json' if prefix!='H10_OBSERVER_FIXED' else G+'/'+prefix+'_REPLAY.json')
     (H/(prefix+'_LATEST.json')).write_text(json.dumps(data,indent=2),encoding='utf-8')
     if prefix=='SINGLE_TRAIN_TRACE':
      out['action_alignment']={k:v for k,v in data.get('action_alignment',{}).items() if not k.startswith('recorded') and not k.startswith('commanded')}
      out['trace_last_frames']=data.get('frames',[])[-2:];out['trace_predictions']=data.get('predictions',[])
     elif prefix in ['SINGLE_TRAIN_PREDICTION','TOLERANCE20_TRAIN_TRACE']:
      out[prefix]['actual_frames']=len(data.get('frames',[]))
      out[prefix]['invalid_frames']=[r['frame'] for r in data.get('frames',[]) if not all(r['geometry_valid'][0])]
      out[prefix]['object_missing_frames']=[r['frame'] for r in data.get('frames',[]) if not r['fresh'][0][0]]
      out[prefix]['predictions']=data.get('predictions',[])
    except OSError:pass
   name=state.get('job');seed=state.get('seed')
   if name and seed:
    base=S+'/jobs/'+name+'/seed'+str(seed)
    for filename in ['public-policy-calls.jsonl','bridge-control-times.jsonl']:
     try:
      size=s.stat(base+'/'+filename).st_size
      with s.open(base+'/'+filename) as f:f.seek(max(0,size-150000));lines=f.read().decode().splitlines()
      rows=[]
      for v in lines[-1:]:
       try:rows.append(json.loads(v))
       except ValueError:pass
      out[filename]=rows
     except OSError:pass
  else:
   D='/opt/qawm-contact/round11/full-task-fixed10-matched-v1';out['training']={}
   for name in ['M0','A2']:
    out['training'][name]={}
    for stage in ['H1','H5','H10']:
     try:
      value=read(s,D+'/runs/'+name+'/'+stage+'/status.json')
      out['training'][name][stage]={k:value.get(k) for k in ['phase','phase_updates','actual_optimizer_updates_this_block','error']}
     except OSError:pass
 finally:s.close();c.close()
(H/'GRASP_COMPACT_LIVE_V3.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
# Preserve complete logs on disk; print only current policy/action/error.
for key in ['public-policy-calls.jsonl','bridge-control-times.jsonl']:
 if key in out:out[key]=[{k:v for k,v in r.items() if k in ['index','failed','error','action','timing','control','physics_s','wall_s']} for r in out[key]]
print(json.dumps(out))
