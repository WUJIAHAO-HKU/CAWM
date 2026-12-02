"""Validated own-checkpoint continuation after correcting RGB marker references."""
from pathlib import Path
import hashlib,json

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def validate(path,payload,resume_path,protocol,stable_keys,phase_key):
    if phase_key!='grounding':raise ValueError('Amendment only enters observation grounding')
    contract=json.loads(Path(path).read_text())
    previous=payload['training_protocol'];role=protocol['variant_id']
    parent=contract['parents'][role]
    if str(Path(resume_path).resolve())!=parent['path'] or sha(resume_path)!=parent['sha256']:
        raise ValueError('Amendment parent checkpoint mismatch')
    if previous['variant_id']!=role or previous['seed']!=protocol['seed'] or protocol['seed']!=0:
        raise ValueError('Own-variant, own-seed continuation required')
    counts=payload['resume']['phase_updates']
    if counts!={'grounding':1000,'H1':0,'H5':0,'H10':0} or payload['resume']['pending']:
        raise ValueError('Only completed1000-grounding/zero-world parent is admitted')
    allowed=set(contract['allowed_binding_changes'])
    for key in stable_keys:
        if previous[key]!=protocol[key] and key not in allowed:raise ValueError('Unapproved resume change:'+key)
    old_files=previous['full_source_files'];new_files=protocol['full_source_files']
    allowed_files=set(contract['allowed_source_changes'])
    for name in old_files.keys()|new_files.keys():
        if old_files.get(name)!=new_files.get(name) and name not in allowed_files:
            raise ValueError('Neural/geometry code changed outside amendment:'+name)
    expected=contract['new_bindings']
    for key,value in expected.items():
        if protocol[key]!=value:raise ValueError('New binding differs from amendment:'+key)
    if old_files['full_model.py']!=new_files['full_model.py']:raise ValueError('Full architecture changed')
    return dict(contract=str(Path(path).resolve()),contract_sha256=sha(path),parent_checkpoint=parent,
        retained_actual_updates=counts,retained_optimizer_sampler_RNG=True,
        correction='Current RGB square-centre reference replaces occlusion-biased visible-colour centroid',
        additional_grounding_updates=4000,joint_world_updates_carried=0)
