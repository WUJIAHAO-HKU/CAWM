"""Read-only audit of what successful grasp/lift frames actually trained."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent;c=connection('10.103.9.37',50791);s=c.open_sftp()
try:
 code=r'''from pathlib import Path
import json,torch,time
torch.set_num_threads(1)
D=Path('/opt/qawm-contact/round11/full-task-fixed10-matched-v1')
events={}
for p in (D/'events').glob('episode-*-events.pt'):
 events[p.name[len('episode-'):-len('-events.pt')]]=torch.load(p,map_location='cpu',weights_only=True)
out=dict(scope='Read-only TRAIN coverage, no training changes',epoch=time.time(),variants={})
for variant in ['M0','A2']:
 out['variants'][variant]={}
 for stage in ['H1','H5','H10']:
  p=D/'runs'/variant/stage/'training.jsonl'
  if not p.exists():continue
  rows=[json.loads(x) for x in p.read_text().splitlines()]
  counts=dict(committed_batches=0,committed_windows=0,positive_RGB_attachment_windows=0,negative_RGB_attachment_windows=0,
    known_attachment_windows=0,first_train_grasp_frame14to24_windows=0)
  example=[];losses=[]
  for r in rows:
   if not r.get('optimizer_committed'):continue
   counts['committed_batches']+=1
   for eid,start in zip(r.get('episode_id',[]),r.get('frame_or_start',[])):
    eid=str(eid);start=int(start);frame=start+3;length=int(stage[1:]);ev=events[eid]
    mask=ev['attachment_mask'][frame:frame+length].bool()
    target=ev['attachment_target'][frame:frame+length]
    positive=bool(((target>=.5)&mask).any());negative=bool(((target<.5)&mask).any())
    counts['committed_windows']+=1;counts['positive_RGB_attachment_windows']+=int(positive)
    counts['negative_RGB_attachment_windows']+=int(negative);counts['known_attachment_windows']+=int(mask.any())
    if eid=='202611030002' and 14<=frame<=24:
     counts['first_train_grasp_frame14to24_windows']+=1;example.append(dict(frame=frame,positive_attachment=positive))
   losses.append({k:v for k,v in r.items() if k in ['loss','terms','stats','gradient_norm','finite_gradients']})
  counts['first_train_grasp_examples']=example
  counts['last_committed_loss_records']=losses[-2:]
  out['variants'][variant][stage]=counts
print(json.dumps(out))
'''
 v=json.loads(execute(c,'/opt/qawm-contact/envs/train/bin/python -c '+shlex.quote(code),timeout=40))
 (H/'GRASP_TRAINING_COVERAGE_V2.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
 for file in ['entry/train_full_joint.py','DATA_READY.json','OWNER_GPU0.json','OWNER_GPU1.json']:
  try:s.get('/opt/qawm-contact/round11/full-task-fixed10-matched-v1/'+file,str(H/('grasp-a100-'+Path(file).name)))
  except OSError:pass
finally:s.close();c.close()
