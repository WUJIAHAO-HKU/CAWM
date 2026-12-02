"""Public-only shard persistence and actual-physics provenance."""
import hashlib,json
from pathlib import Path
from dataclasses import fields
import torch
from .native_model.contracts import PublicObservation
from .effective_physics import effective_settings_sha256

def atomic_json(path,document):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(json.dumps(document,indent=2));temporary.replace(path)

def public_shard(observations,actions,rewards,keypoints,visibility):
    expected={f.name for f in fields(PublicObservation)}
    if set(observations)!=expected:raise ValueError('Shard observation fields must be exactly PublicObservation')
    frames=len(keypoints)
    if frames<1 or len(visibility)!=frames or any(len(x)!=frames for x in observations.values()) or len(actions)!=frames-1 or len(rewards)!=len(actions):raise ValueError('Public capture buffers are not temporally aligned; never truncate silently')
    action_tensor=torch.stack(actions) if actions else torch.empty((0,5),dtype=torch.float32)
    if action_tensor.shape!=(frames-1,5) or not torch.isfinite(action_tensor).all() or (action_tensor.abs()>1).any():raise ValueError('Effective actions must be finite bounded five-dimensional inputs')
    if actions and not torch.equal(torch.stack(observations['previous_action'][1:]),action_tensor):raise ValueError('Observation action memory must equal the effective action passed to the environment')
    return dict(observations={key:torch.stack(value) for key,value in observations.items()},actions=action_tensor,rewards=torch.tensor(rewards,dtype=torch.float32).reshape(-1,1),labels=dict(keypoints_xy_px=torch.stack(keypoints),keypoints_visible=torch.stack(visibility)))

def write_shard_atomic(path,shard):
    path=Path(path);temporary=path.with_suffix('.pt.tmp');torch.save(shard,temporary);temporary.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()

def preserve_failed_public_capture(data,manifest,episode_id,split,observations,actions,rewards,keypoints,visibility,reason):
    # Failed prefixes remain excluded from manifest.episodes, never BC or world training demonstrations.
    data=Path(data);existing=next((x for x in manifest.get('failed_shards',[]) if x['episode_id']==str(episode_id)),None)
    if existing:return existing
    shard=public_shard(observations,actions,rewards,keypoints,visibility);name=f'episode-{episode_id}-unsafe-partial.pt';sha=write_shard_atomic(data/name,shard)
    record=dict(episode_id=str(episode_id),split=split,shard=name,sha256=sha,observations=len(keypoints),actions=len(actions),world_fit_allowed=False,reason_code=str(reason))
    manifest.setdefault('failed_shards',[]).append(record);manifest['physics_data_qa_passed']=False;manifest['world_fit_allowed']=False;atomic_json(data/'manifest.json',manifest);return record

def physics_provenance(out,qualification=None,qualification_source=None):
    out=Path(out);audit_path=out/'effective-physics.json';source_path=out/'source-hashes.json';audit=json.loads(audit_path.read_text()) if audit_path.exists() else None
    settings=None
    if audit is not None:
        settings=effective_settings_sha256(audit)
        if audit.get('effective_settings_sha256') not in (None,settings):raise ValueError('Actual effective-physics fingerprint mismatch')
    source=json.loads(source_path.read_text()) if source_path.exists() else None
    qualification_sha=None
    if qualification_source is not None:
        path=Path(qualification_source)
        if path.exists():qualification_sha=hashlib.sha256(path.read_bytes()).hexdigest()
    # A camera passed flag or successful single probe is not formal physics qualification.
    qualified=bool(settings and qualification and qualification.get('schema')=='qawm-native-arm-physics-qualification-v1' and qualification.get('physical_qualification_passed') is True and qualification.get('effective_settings_sha256')==settings)
    return dict(actual_audit_available=audit is not None,actual_audit_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest() if audit is not None else None,effective_settings_sha256=settings,actual_effective_physics=audit,source_snapshot_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest() if source is not None else None,captured_physics_code_sha256={key:None if source is None else source.get('code',{}).get(key) for key in ['arm_environment.py','arm_config.py','effective_physics.py']},formal_physics_qualification_source=None if qualification_source is None else str(qualification_source),formal_physics_qualification_sha256=qualification_sha,scene_physics_qualified=qualified,qualification_scope='Explicit matched formal physics artifact only; camera/probe/endpoint QA do not promote global/control qualification')
