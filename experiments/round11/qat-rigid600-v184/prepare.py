"""Bind a fresh paired QAT run to the immutable repaired 600-update teacher."""
from pathlib import Path
import hashlib
import json
import shutil
import time

D=Path(__file__).resolve().parent
B=Path('/opt/qawm-contact')
F=B/'round11/rigid-position600-v182'
OLD=B/'round11/fixed10-grasp-repaired-v2/QAT-fixed10-v44'

def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    p=Path(p); q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2));q.replace(p)

def prepare():
    import torch
    torch.set_num_threads(1)
    ready=read(F/'FORMAL_QAT_READY.json');export=ready['teacher'];teacher=Path(export['checkpoint']['path'])
    assert export['final_all600'] is True and sha(teacher)==export['checkpoint']['sha256']
    payload=torch.load(teacher,map_location='cpu',weights_only=True)
    assert payload['resume']['phase_updates']==dict(grounding=0,H1=200,H5=200,H10=200)
    assert payload['rigid_position600_v182']['protocol_sha256']==sha(F/'PROTOCOL.json')
    for name,digest in read(F/'SOURCE_FILES.json').items():
        assert sha(F/name)==digest, name
    parent=read(OLD/'PREPARED_CHAIN_CONTRACT_V56.json')
    if (D/'PREPARED.json').exists():
        saved=read(D/'PREPARED.json')
        assert saved['teacher']['sha256']==sha(teacher)
        assert sha(D/'source/source-manifest.json')==saved['source_manifest_sha256']
        for name,digest in read(D/'source/source-manifest.json')['files'].items():
            assert sha(D/'source'/name)==digest, name
        return saved
    # New directories preserve the previous 178-update teacher and both recipes.
    source=D/'source';campaign=D/'campaign'
    if source.exists() or campaign.exists():
        raise RuntimeError('Partial preparation exists; inspect before recovering')
    shutil.copytree(parent['source'],source,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copytree(parent['campaign'],campaign,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    p=source/'train_task_qat.py';text=p.read_text()
    anchor="  if profiles!=PROFILES or target!=300:raise ValueError('This release binds bothFP16/W8A8 and300 matched optimizer updates')"
    assert text.count(anchor)==1
    text=text.replace(anchor,"  if profiles!=PROFILES or target!=600:raise ValueError('This release binds FP16/W8A8 and 600 matched optimizer updates')")
    text=text.replace('roundrobin by common committed update,100 updates per H at300 total',
                      'roundrobin by common committed update,200 updates per H at600 total')
    anchor="  payload=torch.load(a.teacher,map_location='cpu',weights_only=True)"
    assert text.count(anchor)==1
    text=text.replace(anchor,anchor+"\n  if payload.get('rigid_position600_v182',{}).get('protocol_sha256')!=sha(Path(__file__).resolve().parents[2]/'rigid-position600-v182/PROTOCOL.json'):raise ValueError('Repaired teacher physics provenance differs')")
    compile(text,str(p),'exec');p.write_text(text)
    protocol=payload['training_protocol'];contract=read(campaign/'training_protocol.json')
    binding=dict(checkpoint_sha256=sha(teacher),architecture=payload['architecture'],
        model_source_manifest_sha256=protocol['model_source_manifest_sha256'],
        full_source_sha256=protocol['full_source_sha256'],phase_updates=payload['resume']['phase_updates'],
        parent_campaign_manifest_hashes=protocol['campaign_manifest_hashes'],
        actual_optimizer_buffers={k:int(payload['state_dict'][k]) for k in ['optimizer_steps','world_optimizer_steps','perception_optimizer_steps']},
        initial_weights_only_transfer=protocol['initial_weights_only_transfer'],source_formal_flag=protocol['formal'],
        source_formal_flag_not_promoted=True,source_track='Matched fixed10 repaired-physics600 continuation, inherited pretraining disclosed',
        repaired_training_protocol_sha256=sha(F/'PROTOCOL.json'),position_solver=read(F/'PROTOCOL.json')['position_solver'])
    contract['matched_fixed10_teacher_binding']=binding
    for row in contract['float_joint']['schedule']:row['motion_bearing_optimizer_updates']=200
    contract['QAT']['ordinary_and_contact_updates']=600
    contract['QAT']['explicit_scope']='Repaired600 teacher; fresh train-only calibration;600 paired commits per recipe; bothFP16/W8A8 every commit; fake quantization is not an integer deployment engine'
    contract['QAT']['calibration_windows_per_H']=4
    contract['matched_physical_backend_amendment']['rigid_position_v182']=dict(protocol_sha256=sha(F/'PROTOCOL.json'),source=read(F/'PROTOCOL.json')['position_solver'])
    write(campaign/'training_protocol.json',contract)
    manifest=read(source/'source-manifest.json')
    manifest['files']={p.name:sha(p) for p in source.glob('*.py')}
    manifest['repaired_teacher600_amendment']=dict(parent_manifest_sha256=sha(Path(parent['source'])/'source-manifest.json'),changed_training_recipe='Fresh600 teacher and600 QAT commits, unchanged task/ranking losses and B4',physics='Same v182 teacher/student projected dynamics')
    write(source/'source-manifest.json',manifest)
    from importlib.util import spec_from_file_location,module_from_spec
    spec=spec_from_file_location('qat_protocol_check',source/'protocol.py');module=module_from_spec(spec);spec.loader.exec_module(module)
    bindings=dict(runtime_manifest_sha256=parent['runtime_sha256'],dataset_manifest_sha256=parent['data']['dataset']['sha256'],
        weak_image_label_manifest_sha256=parent['data']['labels']['sha256'],quality_sha256=parent['data']['quality']['sha256'],
        event_manifest_sha256=parent['data']['events']['sha256'],reward_sidecar_manifest_sha256=None)
    module.validate_formal_teacher(payload,contract,architecture=payload['architecture'],bindings=bindings,seed=0)
    prepared=dict(parent,teacher=dict(path=str(teacher),sha256=sha(teacher)),source=str(source),campaign=str(campaign),
        target_optimizer_commits_per_recipe=600,source_manifest_sha256=sha(source/'source-manifest.json'),
        training_protocol_sha256=sha(F/'PROTOCOL.json'),epoch=time.time(),
        status='Exact new600 teacher and training inputs verified; calibration pending',formal_QAT_optimizer_updates=0)
    write(D/'EXACT_TEACHER_BINDING.json',binding);write(D/'PREPARED.json',prepared)
    return prepared

if __name__=='__main__': print(json.dumps(prepare()))
