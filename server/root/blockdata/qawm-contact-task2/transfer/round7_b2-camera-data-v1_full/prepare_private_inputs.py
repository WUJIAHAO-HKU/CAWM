"""4090 trusted rendering-only pose inventory. Never exported as training targets."""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np
import torch

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(root,source):
 root=Path(root);source=Path(source);m=json.loads(source.read_text())
 if [e['episode_id'] for e in m['episodes']]!=[str(202610601+i) for i in range(4)]:raise ValueError('Exact cohort changed')
 if m['full_native_condition_sha256']!='a029561d56524fa8c1d85ba27eda13ffeec05dc4b650356f64674167d7148da8':raise ValueError('Physical parent changed')
 private=root/'private';private.mkdir(exist_ok=False);summary=[]
 for e in m['episodes']:
  path=source.parent/e['shard']
  if sha(path)!=e['sha256']:raise ValueError('Public source changed')
  public=torch.load(path,map_location='cpu',weights_only=True);obs=public['observations'];T=len(obs['rgb'])
  if T!=e['frame_count'] or public['actions'].shape!=(T-1,5):raise ValueError('Dynamic length mismatch')
  for k,shape in [('joint_position_rad',(T,7)),('finger_joint_position_m',(T,2)),('hand_position_m',(T,3))]:
   if obs[k].shape!=shape or not torch.isfinite(obs[k]).all():raise ValueError('Public articulation incomplete')
  run=Path(e['source_run']);dp=run/'collection/isolated-collection-diagnostics.jsonl'
  rows=[json.loads(x) for x in dp.read_text().splitlines() if x];rows=[r for r in rows if str(r['episode_id'])==e['episode_id']]
  if len(rows)<T-1 or [r['step'] for r in rows[:T-1]]!=list(range(1,T)):raise ValueError('Endpoint alignment incomplete')
  initial=[json.loads(x) for x in (run/'collection/isolated-initial-geometry.jsonl').read_text().splitlines() if x]
  init=next(x for x in initial if str(x['episode_id'])==e['episode_id'])
  if init['physics_ticks']!=0 or init['clear'] is not True:raise ValueError('Initial zero-tick source absent')
  h=rows[0]['diagnostic']['reset_history'];cfg=json.loads((run/'collection/dataset/manifest.json').read_text())['scene_config'];u=1/cfg['physics_length_unit_m']
  if h['curriculum']['object_offset_xy_m']!=[0.,0.]:raise ValueError('Unexpected initial object offset')
  reset_source=run.parent/'source/contact_physics_v1/arm_environment.py'
  if sha(reset_source)!='c98ef2d6b0c642321ace423273f41c86766cfa1b05703e02ff03c8ad91d406fc':raise ValueError('Frozen initial assignment source changed')
  # Exactly the original float32 scene assignment/readback conversion.
  p0=torch.tensor(np.asarray(h['declared_source_m'])*u,dtype=torch.float32)/u
  poses=[torch.cat((p0,torch.tensor([1.,0.,0.,0.])))]
  for j,row in enumerate(rows[:T-1]):
   if not torch.equal(torch.tensor(row['effective_action'],dtype=torch.float32),public['actions'][j]):raise ValueError('Action/endpoint alignment differs')
   d=row['diagnostic'];p=torch.tensor(d['object_position_m'],dtype=torch.float32);q=torch.tensor(d['object_quaternion_wxyz'],dtype=torch.float32)
   if p.shape!=(3,) or q.shape!=(4,) or not torch.isfinite(p).all() or not torch.isfinite(q).all():raise ValueError('Missing object render placement')
   poses.append(torch.cat((p,q)))
  payload={'poses_m_wxyz':torch.stack(poses),'source_shard_sha256':e['sha256'],'private_endpoint_source_sha256':sha(dp),'initial_state_source':'frozen_reset_assignment_at_zero_physics_ticks','initial_assignment_source_sha256':sha(reset_source)}
  torch.save(payload,private/(e['episode_id']+'.pt'))
  summary.append(dict(episode_id=e['episode_id'],frames=T,actions=T-1,source_shard_sha256=e['sha256'],private_endpoint_source_sha256=sha(dp),private_pose_complete=True,initial_zero_tick_assignment=True))
 result=dict(schema='qawm-trusted-rerender-input-audit-v1',source_dataset_manifest_sha256=sha(source),camera_condition_sha256=sha(root/'sensor-contract.json'),episodes=summary,private_pose_exported=False,training_object_truth_targets=False)
 (root/'input-audit.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--source',required=True);a=p.parse_args();main(a.root,a.source)
