"""Bind an actual completed own fitting seed, preserving AdamW/RNG state."""
from pathlib import Path
import argparse,hashlib,json,os,shutil

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--role',choices=['M0','A2'],required=True);p.add_argument('--seed',choices=[1,2],type=int,required=True)
 p.add_argument('--phase-ready',type=Path,required=True);p.add_argument('--parent',type=Path,required=True);a=p.parse_args()
 import torch
 phase=json.loads(a.phase_ready.read_text());payload=torch.load(a.parent,map_location='cpu',weights_only=True)
 previous=payload['training_protocol'];resume=payload['resume']
 assert previous['formal'] and previous['variant_id']==a.role and previous['seed']==a.seed
 assert resume['phase_key']=='H5' and not resume['pending']
 assert resume['phase_updates']==dict(grounding=5000,H1=100,H5=100,H10=0)
 folder=a.phase_ready.parent/'parents'/(a.role+'-seed'+str(a.seed));folder.mkdir(parents=True,exist_ok=True)
 digest=sha(a.parent);snapshot=folder/'H5-complete.pt'
 if not snapshot.exists():
  try:os.link(a.parent,snapshot)
  except OSError:shutil.copy2(a.parent,snapshot)
 assert sha(snapshot)==digest
 keys=['architecture','model_source','model_source_manifest_sha256','runtime_manifest_sha256','training_recipe_sha256','full_source_sha256',
  'dataset_manifest_sha256','weak_image_label_manifest_sha256','quality_sha256','event_manifest_sha256','reward_sidecar_manifest_sha256','campaign_manifest_hashes']
 value=dict(schema='qawm-matched-expanded-H10-parent-v1',role=a.role,seed=a.seed,
  parent=dict(path=str(a.parent.resolve()),sha256=digest,immutable_snapshot=str(snapshot)),
  allowed_binding_changes=['full_source_sha256','dataset_manifest_sha256','weak_image_label_manifest_sha256','quality_sha256','event_manifest_sha256','reward_sidecar_manifest_sha256','campaign_manifest_hashes'],
  expected_old_protocol={key:previous[key] for key in keys},expected_new_protocol=phase['expected_new_protocol'],
  frozen_phase_ready_sha256=sha(a.phase_ready),optimizer_reset=False)
 out=folder/'RESUME_AMENDMENT.json'
 if out.exists():assert json.loads(out.read_text())==value,'Preserve the existing own-seed phase parent'
 else:out.write_text(json.dumps(value,indent=2)+chr(10))
 print(json.dumps(dict(contract=str(out),parent_checkpoint_sha256=digest,actual_parent_counts=resume['phase_updates'],seed=a.seed)))
if __name__=='__main__':main()
