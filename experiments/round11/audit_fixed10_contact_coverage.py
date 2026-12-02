from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent;c=connection('10.103.9.37',50791)
try:
 code=r'''from pathlib import Path
import json,torch,time
torch.set_num_threads(1)
D=Path('/opt/qawm-contact/round11/full-task-fixed10-matched-v1');dm=json.loads((D/'dataset/manifest.json').read_text())
episodes={};counts={}
for e in dm['episodes']:
 eid=e['episode_id'];p=D/'dataset'/e['shard'];raw=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
 ev=torch.load(D/'events'/('episode-'+eid+'-events.pt'),map_location='cpu',weights_only=True)
 fit=torch.load(D/'labels'/('episode-'+eid+'-labels.pt'),map_location='cpu',weights_only=True)
 episodes[eid]=dict(actions=raw['actions'],attachment=ev['attachment_mask'].bool().any((1,2)),fit=fit)
def group(eid,start,H=1):
 e=episodes[eid];t=start+3;attachment=bool(e['attachment'][t:t+H].any())
 moved=float((e['fit']['com_projection_px'][t+H,0]-e['fit']['com_projection_px'][t,0]).norm())>2
 opening=bool((e['actions'][t:t+H,4]>.2).any())
 return dict(any_finger_RGB_attachment=attachment,fixed_RGB_motion=moved,opening_action=opening)
candidate={k:0 for k in ['any_finger_RGB_attachment','fixed_RGB_motion','opening_action']};total=0
for eid,e in episodes.items():
 for t in range(len(e['actions'])-3):
  total+=1
  for k,v in group(eid,t).items():candidate[k]+=int(v)
result=dict(epoch=time.time(),candidate_windows=total,candidate_group_counts=candidate,training={})
for variant in ['M0','A2']:
 path=D/'runs'/variant/'H1/training.jsonl';accepted={k:0 for k in candidate};attempted={k:0 for k in candidate};n=0;attempts=0;reasons={};screen={}
 for line in path.read_text().splitlines():
  r=json.loads(line)
  if r.get('type')=='causal_neural_screen':
   key='accepted' if r['eligible'] else 'rejected';screen[key]=screen.get(key,0)+1;continue
  if not r.get('episode_id'):continue
  for eid,start in zip(r['episode_id'],r['frame_or_start']):
   attempts+=1
   for k,v in group(eid,start).items():attempted[k]+=int(v)
   if r.get('optimizer_committed'):
    n+=1
    for k,v in group(eid,start).items():accepted[k]+=int(v)
  if r.get('rejected'):reasons[str(r['rejected'])]=reasons.get(str(r['rejected']),0)+1
 result['training'][variant]=dict(actual_accepted_windows=n,accepted_group_counts=accepted,
  attempted_joint_windows=attempts,attempted_group_counts=attempted,neural_screens=screen,rejected_reasons=reasons)
print(json.dumps(result))'''
 v=json.loads(execute(c,'/opt/qawm-contact/envs/train/bin/python -c '+shlex.quote(code),timeout=25))
 (H/'FIXED10_CONTACT_COVERAGE_AUDIT.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:c.close()

c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 p='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v2-reprojection10px/jobs/M0-H1-U10/seed2026112101/attempt.json.gz'
 import gzip
 with s.open(p,'rb') as f:
  with gzip.GzipFile(fileobj=f) as z:r=json.load(z)
 v={k:r.get(k) for k in ['executed_controls','outcome','error','failed_policy_timing','failure_record']}
 (H/'FIXED10_STEP54_FAILURE.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:s.close();c.close()
