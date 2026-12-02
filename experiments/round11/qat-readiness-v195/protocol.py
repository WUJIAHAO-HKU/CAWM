"""Immutable formal-teacher/data binding; no legacy/pilot promotion."""
import hashlib,json,sys
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def verified_source(path,expected):
    root=Path(path).resolve();file=root/'source-manifest.json'
    if sha(file)!=expected:raise ValueError('Explicit source-manifest SHA mismatch:'+str(root))
    doc=json.loads(file.read_text());entries=doc.get('files',{})
    if not entries:raise ValueError('Source manifest has no file table')
    for name,digest in entries.items():
        item=(root/name).resolve()
        if not item.is_relative_to(root) or sha(item)!=digest:raise ValueError('Source file changed:'+name)
    return doc

def validate_formal_teacher(payload,training_contract,*,architecture,bindings,seed):
    if payload.get('architecture')!=architecture or payload.get('quantization_architecture'):
        raise ValueError('A completed formal FP32 full-model teacher is required; no old/core/QAT checkpoint')
    protocol=payload.get('training_protocol',{});counts=payload.get('resume',{}).get('phase_updates',{})
    matched=training_contract.get('matched_fixed10_teacher_binding')
    if matched:
        if protocol.get('variant_id')!='M0' or protocol.get('seed')!=seed:raise ValueError('Wrong registered fixed10 M0 teacher')
        if protocol.get('formal')!=matched['source_formal_flag']:raise ValueError('Teacher source scope was changed')
        if protocol.get('full_source_sha256')!=matched['full_source_sha256']:raise ValueError('Wrong actual float trainer')
        if payload.get('resume',{}).get('phase_updates')!=matched['phase_updates']:raise ValueError('Registered complete fixed10 budgets differ')
        if protocol.get('all_active_learned_modules_trainable') is not True:raise ValueError('Full trainable teacher required')
        for key,value in bindings.items():
            if protocol.get(key)!=value:raise ValueError('Teacher data/runtime binding mismatch:'+key)
        for key,value in matched['actual_optimizer_buffers'].items():
            if int(payload['state_dict'][key])!=value:raise ValueError('Actual pretrained/new-data optimizer counter mismatch:'+key)
        return dict(float_phase_updates=payload['resume']['phase_updates'],
            float_world_optimizer_steps=matched['actual_optimizer_buffers']['world_optimizer_steps'],
            float_grounding_optimizer_steps=matched['actual_optimizer_buffers']['perception_optimizer_steps'],
            track=matched['source_track'],inherited_pretraining_disclosed=True,original_formal_flag_preserved=True)
    if protocol.get('formal') is not True or protocol.get('variant_id','M0')!='M0':raise ValueError('Teacher must be the formal complete M0 model')
    if protocol.get('seed')!=seed:raise ValueError('Teacher/QAT seed binding differs')
    expected={'grounding':training_contract['observation_grounding']['optimizer_updates'],
              **{f"H{row['H']}":row['motion_bearing_optimizer_updates'] for row in training_contract['float_joint']['schedule']}}
    repair_updates=training_contract.get('perception_repair',{}).get('updates',0)
    if repair_updates:
        expected['perception_repair']=repair_updates
    if any(counts.get(k)!=v for k,v in expected.items()):raise ValueError('Formal FP32 teacher budget incomplete:'+str(counts))
    if protocol.get('all_active_learned_modules_trainable') is not True:raise ValueError('Teacher was not the full trainable model')
    for key,value in bindings.items():
        if protocol.get(key)!=value:raise ValueError('Teacher binding mismatch:'+key)
    actual_world=int(payload['state_dict']['world_optimizer_steps']);actual_ground=int(payload['state_dict']['perception_optimizer_steps'])
    if actual_world!=sum(expected['H'+str(row['H'])] for row in training_contract['float_joint']['schedule']) or actual_ground!=expected['grounding']+repair_updates:
        raise ValueError('Formal teacher counters disagree with completed phase budgets')
    if repair_updates and int(payload['state_dict']['optimizer_steps'])!=actual_world+actual_ground:raise ValueError('Actual total optimizer count differs from fair stages')
    return dict(float_phase_updates=counts,float_world_optimizer_steps=actual_world,float_grounding_optimizer_steps=actual_ground)

def validate_train_ids(dataset,contract):
    found={str(e['entry']['episode_id']) for e in dataset.episodes if e['entry']['split']=='train'}
    expected=set(contract['data']['training'])
    if found!=expected:raise ValueError('QAT must use exactly the frozen formal training groups; no development/heldout migration')
    if not dataset.readiness()['event_sidecar_supplied']:raise ValueError('Nine-event RGB-supervision sidecar required')

def atomic_json(path,value):
    path=Path(path);temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)

def verify_imported_module(name,expected_file):
    module=sys.modules.get(name)
    if module is None or not getattr(module,'__file__',None) or sha(module.__file__)!=sha(expected_file):
        raise ValueError('Stale/wrong imported source:'+name)
    return dict(path=str(Path(module.__file__).resolve()),sha256=sha(module.__file__))

def sample_identifiers(dataset,selected):
    return [{'episode_id':str(dataset.episodes[row]['entry']['episode_id']),'start':int(start),
        'public_shard_sha256':dataset.episodes[row]['entry']['sha256']} for row,start in selected]
