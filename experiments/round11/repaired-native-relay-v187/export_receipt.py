"""Create immutable native metadata from an actual completed repaired stage."""
from pathlib import Path
import argparse,hashlib,json
import torch

F=Path('/opt/qawm-contact/round11/rigid-position600-v182')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main():
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser();parser.add_argument('--variant',choices=['M0','A1','A2','A3'],required=True);parser.add_argument('--horizon',type=int,choices=[1,5,10],required=True);args=parser.parse_args()
    export_dir=F/'exports'/args.variant/('H'+str(args.horizon));export=read(export_dir/'EXPORT.json')
    checkpoint=export_dir/'checkpoint.pt';assert sha(checkpoint)==export['checkpoint']['sha256']
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True);cfg=read(F/'PROTOCOL.json');parent=cfg['parents'][args.variant]
    old=torch.load(parent['checkpoint']['path'],map_location='cpu',weights_only=True)
    assert set(payload['state_dict'])==set(old['state_dict'])
    assert all(payload['state_dict'][k].shape==old['state_dict'][k].shape for k in old['state_dict'])
    actual=payload['resume']['phase_updates'];assert actual==export['phase_updates']
    assert actual['H'+str(args.horizon)]==200 and actual['grounding']==0
    assert payload['training_protocol']['variant_id']==args.variant
    assert payload['rigid_position600_v182']['protocol_sha256']==sha(F/'PROTOCOL.json')
    assert payload['training_protocol']['dataset_manifest_sha256']==cfg['data']['manifests']['dataset']['sha256']
    admission=payload['rigid_position600_v182']['model_receipts'][-1]['position_solver']['admission']
    assert admission['position_source_sha256']==sha(F/'rotational_position.py')
    assert admission['support_source_sha256']==sha(F/'full_support_position.py')
    for name,digest in read(F/'SOURCE_FILES.json').items():assert sha(F/name)==digest
    receipt=dict(scope='fixed10_actual_repaired600_trained_stage',variant_id=args.variant,training_episodes=10,trained_horizon=args.horizon,
        interim_training_progress=not export['final_all600'],snapshot_sha256=parent['snapshot_sha256'],checkpoint_sha256=sha(checkpoint),
        logical_parameters=parent['logical_parameters'],actual_phase_updates=actual,
        world_optimizer_steps=int(payload['state_dict']['world_optimizer_steps']),
        global_qualification_flags={k:bool(payload['state_dict'][k]) for k in ['scene_qualified','target_marker_qualified','orientation_qualified']},
        training_protocol_sha256=sha(F/'PROTOCOL.json'),position_solver=cfg['position_solver'],
        repaired_training_provenance=dict(actual_phase_updates=actual,same10_episodes=True,
            visual_auxiliary_updates_separate=48,pretraining_lineage=parent['pretraining_lineage'],
            original300_parent=parent['checkpoint'],numerical_training_protocol_sha256=sha(F/'PROTOCOL.json'),
            position_solver_admission=admission,neural_state_keys_and_shapes_equal_to_parent=True),
        float_training_entry=payload['training_protocol']['full_source_sha256'],final_all600=export['final_all600'])
    p=export_dir/'NATIVE_TRAINING_RECEIPT.json';text=json.dumps(receipt,indent=2)+'\n'
    if p.exists():assert p.read_text()==text
    else:
        tmp=p.with_suffix('.pending');tmp.write_text(text);tmp.replace(p)
    print(json.dumps(dict(checkpoint=dict(path=str(checkpoint),sha256=sha(checkpoint)),receipt=dict(path=str(p),sha256=sha(p)),export=export)))
if __name__=='__main__':main()
