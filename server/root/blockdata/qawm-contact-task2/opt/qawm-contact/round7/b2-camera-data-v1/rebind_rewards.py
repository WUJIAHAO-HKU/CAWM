"""Metadata-only camera rebinding of already frozen scalar environment feedback."""
from pathlib import Path
import argparse,json,hashlib,os,shutil
import torch
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(root):
 root=Path(root);data=json.loads((root/'dataset/manifest.json').read_text());oldroot=Path('/opt/qawm-contact/round6/formal-data601-v1/safe-public-v2');old=json.loads((oldroot/'rewards/manifest.json').read_text());od={e['episode_id']:e for e in old['episodes']};out=root/'rewards';out.mkdir(exist_ok=False);entries=[]
 for e in data['episodes']:
  src=od[e['episode_id']]
  if src['source_shard_sha256']!=e['physical_source_shard_sha256']:raise ValueError('Reward physical frame lineage differs')
  p=oldroot/'rewards'/src['shard']
  if sha(p)!=src['sha256']:raise ValueError('Original trusted scalar bytes changed')
  values=torch.load(p,map_location='cpu',weights_only=True)
  if set(values)!={'rewards'} or values['rewards'].shape!=(e['frame_count']-1,1):raise ValueError('Scalar frame alignment differs')
  dest=out/src['shard']
  try:os.link(p,dest)
  except OSError:shutil.copyfile(p,dest)
  if sha(dest)!=src['sha256']:raise ValueError('Scalar byte reuse failed')
  entries.append(dict(src,source_shard_sha256=e['sha256'],physical_source_shard_sha256=src['source_shard_sha256']))
 result=dict(old,source_dataset_manifest_sha256=sha(root/'dataset/manifest.json'),episodes=entries,camera_condition_sha256=sha(root/'sensor-contract.json'),physical_parent_reward_manifest_sha256=sha(oldroot/'rewards/manifest.json'),camera_rebinding_only=True,rewards_recomputed=False,all_scalar_artifact_bytes_reused=True)
 (out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n');print(sha(out/'manifest.json'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();main(a.root)
