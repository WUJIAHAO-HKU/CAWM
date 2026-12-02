"""Strict full-cohort source binding, with exact scalar/event tensor contracts."""
import argparse,hashlib,json,time
from pathlib import Path
import torch
IDS=[str(202610601+i) for i in range(4)]
CONDITION='a029561d56524fa8c1d85ba27eda13ffeec05dc4b650356f64674167d7148da8'
SOURCE_SHA='f3f3aca969fad8d2ccd8c791a2d5b2e9d6dcbe5e045d092140e134726609a032'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def finalize(root):
 paths=dict(dataset=root/'dataset/manifest.json',labels=root/'labels-v5-cadclip/manifest.json',quality=root/'dataset/transition-quality-mask.json',events=root/'events-v5-cadclip/manifest.json',reward=root/'rewards/manifest.json')
 docs={k:json.loads(v.read_text()) for k,v in paths.items()};data=docs['dataset'];digest=sha(paths['dataset'])
 camera=sha(root/'sensor-contract.json')
 for key,doc in docs.items():
  if doc.get('camera_condition_sha256')!=camera:raise ValueError(key+' B2 camera condition mismatch')
 if data['full_native_condition_sha256']!=CONDITION or data['prefix_for_label_precomputation_only']:raise ValueError('Final native condition/source mismatch')
 if data['public_actuator_constraint']['grip_force_limit_n']!=30e-9:raise ValueError('SI actuator metadata mismatch')
 if [e['episode_id'] for e in data['episodes']]!=IDS or any(e['split']!='train' for e in data['episodes']):raise ValueError('Full TRAIN cohort missing/mixed')
 for k in ['labels','quality','events','reward']:
  if docs[k]['source_dataset_manifest_sha256']!=digest:raise ValueError(k+' source checksum mismatch')
 for k in ['labels','events','reward']:
  if [e['episode_id'] for e in docs[k]['episodes']]!=IDS:raise ValueError(k+' full coverage missing')
 if docs['events']['source_fit_manifest_sha256']!=sha(paths['labels']) or docs['events']['quality_mask_sha256']!=sha(paths['quality']):raise ValueError('Event source mismatch')
 reward=docs['reward'];contract=Path('/opt/qawm-contact/round6/formal-main-campaign-v4/reward_contract.json')
 if reward['environment_feedback_source_sha256']!=SOURCE_SHA or reward['reward_contract_sha256']!=sha(contract) or reward['input_to_model'] is not False:raise ValueError('Trusted scalar contract mismatch')
 maps={k:{e['episode_id']:e for e in docs[k]['episodes']} for k in ['labels','quality','events','reward']};coverage=[]
 for e in data['episodes']:
  eid=e['episode_id'];p=paths['dataset'].parent/e['shard']
  if sha(p)!=e['sha256']:raise ValueError('Public shard changed')
  raw=torch.load(p,map_location='cpu',weights_only=True);T=len(raw['observations']['rgb'])
  if T!=e['frame_count'] or not 2<=T<=33 or raw['actions'].shape!=(T-1,5) or raw['rewards'].shape!=(T-1,1):raise ValueError('Actual-length safe-prefix tensor contract mismatch')
  for k in ['labels','quality','events','reward']:
   if maps[k][eid]['source_shard_sha256']!=e['sha256']:raise ValueError(k+' episode source mismatch')
  q=maps['quality'][eid]['transition_allowed']
  if len(q)!=T-1 or any(v is not True for v in q):raise ValueError('Whole episode physical QA incomplete/rejected')
  loaded={}
  for k in ['labels','events','reward']:
   ep=maps[k][eid];p=paths[k].parent/ep['shard']
   if sha(p)!=ep['sha256']:raise ValueError(k+' artifact changed')
   loaded[k]=torch.load(p,map_location='cpu',weights_only=True)
  r=loaded['reward']
  if set(r)!={'rewards'} or r['rewards'].shape!=(T-1,1) or not r['rewards'].is_floating_point() or not torch.isfinite(r['rewards']).all():raise ValueError('Scalar-only reward schema violated')
  event=loaded['events']
  if set(event)!={'event_target','event_mask','event_confidence'} or any(v.shape!=(T-1,3,3) for v in event.values()):raise ValueError('Nine-slot event schema violated')
  if event['event_mask'].dtype!=torch.bool or not torch.isfinite(event['event_target']).all() or not torch.isfinite(event['event_confidence']).all():raise ValueError('Invalid masked event tensors')
  labels=loaded['labels'];valid=labels['fit_valid'].bool();com=labels['com_projection_visible'].bool().all(-1);corner=labels['object_corners_visible'].bool().flatten(1).any(-1)
  if len(valid)!=T:raise ValueError('LabelT mismatch')
  windows={}
  for H in [1,5,10]:
   rows=[]
   for start in range(T-3-H):
    anchor=start+3;current=bool(valid[anchor] and com[anchor]);velocity=bool(valid[anchor-1] and com[anchor-1] and current)
    futures=(com|corner)[anchor+1:anchor+H+1]
    rows.append(dict(start=start,anchor=anchor,history_current_valid=current,continuous_RGB_velocity_valid=velocity,masked_motion_eligible=bool(velocity and futures.any()),strict_all_future=bool(velocity and futures.all()),terminal_H=bool(velocity and futures[-1]),per_offset_target_valid=futures.tolist()))
   windows[str(H)]=dict(raw_windows=len(rows),masked_motion_eligible=sum(r['masked_motion_eligible'] for r in rows),strict_all_future=sum(r['strict_all_future'] for r in rows),terminal_H=sum(r['terminal_H'] for r in rows),windows=rows)
  coverage.append(dict(episode_id=eid,observations=T,fit_accepted=int(valid.sum()),windows=windows,event_counts=maps['events'][eid]['counts_positive_negative_unknown']))
 report=dict(schema='qawm-formal-safe-prefix-window-coverage-v2',source_dataset_manifest_sha256=digest,burn_in=3,burn_in_observations=4,episodes=coverage,raw_windows_computed_from_actual_T=True,future_offset_masking=True,full_H10_validation_claimed=False)
 (root/'window-coverage.json').write_text(json.dumps(report,indent=2))
 admission=Path('/opt/qawm-contact/round6/formal-main-campaign-v4/data-admission-contract.json')
 if data['data_admission_contract_sha256']!=sha(admission):raise ValueError('Admission contract changed')
 for k in ['labels','quality','events','reward']:
  if docs[k].get('data_admission_contract_sha256')!=sha(admission):raise ValueError(k+' admission contract mismatch')
 if sum(e['windows']['10']['masked_motion_eligible'] for e in coverage)<4:raise ValueError('needs_data: fewer than four distinct complete burn3/H10 windows with visible future references')
 if not sum(e['fit_accepted'] for e in coverage):raise ValueError('needs_data: no accepted current-RGB fit; empty labels cannot authorize formal joint training')
 for H in ['1','5','10']:
  if not sum(e['windows'][H]['masked_motion_eligible'] for e in coverage):raise ValueError('needs_data: zero eligible RGB-supervised H'+H+' windows')
 ready=dict(schema='qawm-formal-training-ready-bindings-v1',status='ready',camera_condition_sha256=camera,physical_parent_full_condition_sha256=CONDITION,data_admission_contract_sha256=sha(admission),episode_ids=IDS,full_native_condition_sha256=CONDITION,created_epoch=time.time(),**{k:dict(path=str(p.resolve()),sha256=sha(p)) for k,p in paths.items()})
 tmp=root/'ready-bindings.tmp';tmp.write_text(json.dumps(ready,indent=2));tmp.replace(root/'ready-bindings.json');return ready
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();print(json.dumps(finalize(a.root),indent=2))
