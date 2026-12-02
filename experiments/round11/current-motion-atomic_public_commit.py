"""Small atomic public-frame transactions for later reserved collectors.

An atomically published receipt commits ONE completed control, its measured next
frame, executed action and scalar feedback. The receipt is authoritative; a
rolling index is only a convenience. Recovery never invents episode completion,
never accepts an incomplete control, and never resumes a physical simulator by
concatenating a new reset onto an old log.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from pathlib import Path
import hashlib,json,math,os,re,threading,uuid
import torch
from Mini.contact_physics_v1.native_model.contracts import PublicObservation
from Mini.contact_physics_v1.native_model.data import validate_shard

SCHEMA='qawm-atomic-public-control-log-v1'
LABEL_KEYS={'keypoints_xy_px','keypoints_visible'}
FLAGS=('control_completed','native_guard_passed','original_mesh_guard_passed',
       'outer_proxy_guard_passed','public_boundary_passed','rgb_proprio_aligned')


class CommitRejected(ValueError):pass
class CommitIntegrityError(ValueError):pass


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def _sync_directory(path):
    if os.name=='nt':return # file fsync+atomic replace are retained on Windows
    fd=os.open(str(path),os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def _atomic(path,writer,*,replace=False):
    path=Path(path)
    if path.exists() and not replace:raise FileExistsError('Immutable commit exists:'+str(path))
    temporary=path.with_name('.'+path.name+'.pending-'+uuid.uuid4().hex)
    with temporary.open('xb') as stream:
        writer(stream);stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path);_sync_directory(path.parent)


def _json(path,value,*,replace=False):
    encoded=json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    _atomic(path,lambda stream:stream.write(encoded),replace=replace)


def _snapshot(value):
    if not torch.is_tensor(value):raise TypeError('Public frame/action/feedback fields must be tensors')
    result=value.detach().to('cpu').clone(memory_format=torch.contiguous_format)
    if result.untyped_storage().nbytes()!=result.numel()*result.element_size():raise CommitRejected('Snapshot retained unrelated storage')
    return result


def _public(observation,image_size):
    raw=observation.__dict__ if isinstance(observation,PublicObservation) else observation
    public=PublicObservation.from_dict(raw,image_size)
    if len(public.rgb)!=1:raise CommitRejected('One actual endpoint frame per commit required')
    return {key:_snapshot(getattr(public,key)) for key in public.__dataclass_fields__}


def _labels(labels):
    labels={} if labels is None else labels
    if set(labels) not in (set(),LABEL_KEYS):raise CommitRejected('Only paired RGB-visible keypoint annotations allowed')
    result={k:_snapshot(v) for k,v in labels.items()}
    if result:
        if result['keypoints_xy_px'].shape!=(1,2,2,2) or result['keypoints_visible'].shape!=(1,2,2):raise CommitRejected('Wrong per-frame RGB keypoint annotation shape')
        if not all(bool(torch.isfinite(v).all()) for v in result.values()):raise CommitRejected('Nonfinite RGB annotations')
        mask=result['keypoints_visible']
        if bool(((mask<0)|(mask>1)).any()):raise CommitRejected('Invalid annotation mask')
    return result


def _transition(action,reward,observation):
    action=_snapshot(action);reward=_snapshot(reward)
    if action.shape==(5,):action=action[None].clone()
    if reward.shape==(1,):reward=reward[None].clone()
    if action.shape!=(1,5) or not action.is_floating_point() or not bool(torch.isfinite(action).all()) or bool((action.abs()>1).any()):raise CommitRejected('Finite actual executed5D action required')
    if reward.shape!=(1,1) or not reward.is_floating_point() or not bool(torch.isfinite(reward).all()):raise CommitRejected('Finite environment scalar feedback required')
    if not torch.allclose(observation['previous_action'].to(action),action,atol=1e-6,rtol=0):raise CommitRejected('Next frame does not remember the actual executed action')
    return action,reward


@dataclass(frozen=True)
class CompleteControlQA:
    physics_ticks: int
    sim_time_start_s: float
    sim_time_end_s: float
    observation_time_s: float
    control_completed: bool
    native_guard_passed: bool
    original_mesh_guard_passed: bool
    outer_proxy_guard_passed: bool
    public_boundary_passed: bool
    rgb_proprio_aligned: bool

    def validate(self,context,previous_time):
        if any(type(getattr(self,k)) is not bool or getattr(self,k) is not True for k in FLAGS):raise CommitRejected('Unsafe/incomplete control is not a public commit')
        if type(self.physics_ticks) is not int or self.physics_ticks!=context['expected_physics_ticks']:raise CommitRejected('Full declared physics-tick interval required')
        times=(self.sim_time_start_s,self.sim_time_end_s,self.observation_time_s)
        if not all(math.isfinite(float(v)) for v in times):raise CommitRejected('Finite native timestamps required')
        tol=1e-9 # timestamp alignment only, no physical/geometry tolerance change
        if abs(self.sim_time_start_s-previous_time)>tol:raise CommitRejected('Control timestamp does not continue last committed frame')
        if abs(self.sim_time_end_s-self.sim_time_start_s-context['control_period_s'])>tol:raise CommitRejected('Control interval duration mismatch')
        if abs(self.observation_time_s-self.sim_time_end_s)>tol:raise CommitRejected('RGB/proprio snapshot is not from completed endpoint')


class PublicCommitWriter:
    def __init__(self,directory,*,episode_id,reset_group,split,source_hashes,
                 initial_sim_time_s,image_size=512,expected_physics_ticks=400,
                 control_period_s=.1,target_transitions=32):
        self.root=Path(directory).resolve();self.root.mkdir(parents=True,exist_ok=False)
        if split not in ('train','validation','prediction_holdout','prediction_test','evaluation'):raise ValueError('Explicit data split required')
        if not source_hashes or any(not isinstance(k,str) or not isinstance(v,str) or not re.fullmatch('[0-9a-fA-F]{64}',v) for k,v in source_hashes.items()):raise ValueError('Actual frozen source SHA256 map required')
        if image_size<32 or expected_physics_ticks!=400 or control_period_s<=0 or target_transitions<1:raise ValueError('Declared400-tick control contract required')
        if not math.isfinite(float(initial_sim_time_s)):raise ValueError('Finite initial native time required')
        self.context=dict(schema=SCHEMA,episode_id=str(episode_id),reset_group=str(reset_group),split=split,
            source_hashes={k:v.lower() for k,v in source_hashes.items()},image_size=image_size,
            initial_sim_time_s=float(initial_sim_time_s),expected_physics_ticks=expected_physics_ticks,
            control_period_s=float(control_period_s),target_transitions=target_transitions,
            policy_input='PublicObservation only; QA receipts are offline curation',simulator_truth_exported=False)
        _json(self.root/'context.json',self.context)
        self.context_sha=sha(self.root/'context.json');self.lock=threading.Lock()
        self.initialized=False;self.next_step=0;self.parent=self.context_sha;self.time=float(initial_sim_time_s)
        self.label_keys=None;self.entries=[]

    def _index(self):
        _json(self.root/'index.json',dict(schema=SCHEMA,context_sha256=self.context_sha,
            initial_committed=self.initialized,committed_transitions=self.next_step,
            observed_frames=self.next_step+1 if self.initialized else 0,entries=self.entries,
            episode_complete_not_inferred=True),replace=True)

    def commit_initial(self,observation,*,initialization_checks_passed,image_labels=None):
        with self.lock:
            if self.initialized:raise CommitRejected('Initial frame already committed')
            if initialization_checks_passed is not True:raise CommitRejected('Initial camera/boundary/scene checks required')
            obs=_public(observation,self.context['image_size']);labels=_labels(image_labels)
            payload=self.root/'initial.pt';_atomic(payload,lambda stream:torch.save(dict(observation=obs,image_labels=labels),stream))
            receipt=self.root/'initial.json'
            _json(receipt,dict(schema=SCHEMA,step_index=-1,frame_index=0,context_sha256=self.context_sha,
                parent_receipt_sha256=self.parent,payload=payload.name,payload_sha256=sha(payload),
                initial_checks_passed=True,sim_time_s=self.time))
            self.parent=sha(receipt);self.initialized=True;self.label_keys=set(labels)
            self._index();return self.parent

    def commit_step(self,step_index,*,action,reward,next_observation,qa:CompleteControlQA,image_labels=None):
        with self.lock:
            if not self.initialized or type(step_index) is not int or step_index!=self.next_step:raise CommitRejected('Commit indices must be contiguous, unique and follow initial frame')
            if step_index>=self.context['target_transitions']:raise CommitRejected('Declared acquisition budget already reached')
            qa.validate(self.context,self.time)
            obs=_public(next_observation,self.context['image_size']);labels=_labels(image_labels)
            if set(labels)!=self.label_keys:raise CommitRejected('RGB annotation fields changed inside capture')
            action,reward=_transition(action,reward,obs)
            stem=f'step-{step_index:06d}';payload=self.root/(stem+'.pt')
            _atomic(payload,lambda stream:torch.save(dict(observation=obs,image_labels=labels,actions=action,rewards=reward),stream))
            receipt=self.root/(stem+'.json')
            _json(receipt,dict(schema=SCHEMA,step_index=step_index,frame_index=step_index+1,
                context_sha256=self.context_sha,parent_receipt_sha256=self.parent,
                payload=payload.name,payload_sha256=sha(payload),quality=asdict(qa),input_to_model=False))
            entry=dict(step_index=step_index,receipt=receipt.name,receipt_sha256=sha(receipt),payload=payload.name,payload_sha256=sha(payload))
            self.parent=entry['receipt_sha256'];self.time=qa.sim_time_end_s;self.next_step+=1;self.entries.append(entry)
            self._index();return self.parent


def recover_committed_prefix(directory,*,expected_source_hashes=None):
    root=Path(directory).resolve();context_path=root/'context.json'
    context=json.loads(context_path.read_text());context_sha=sha(context_path)
    if context.get('schema')!=SCHEMA:raise CommitIntegrityError('Wrong commit schema')
    if expected_source_hashes is not None and context['source_hashes']!={k:v.lower() for k,v in expected_source_hashes.items()}:raise CommitIntegrityError('Source snapshot mismatch')
    initial=root/'initial.json'
    if not initial.exists():return dict(context=context,context_sha256=context_sha,frames=[],steps=[],committed_transitions=0,needs_data=True,reason='no atomically committed initial frame')
    parent=context_sha;time_value=context['initial_sim_time_s'];frames=[];steps=[]
    for step in range(-1,context['target_transitions']):
        receipt=root/('initial.json' if step<0 else f'step-{step:06d}.json')
        if not receipt.is_file():break
        item=json.loads(receipt.read_text())
        if item.get('schema')!=SCHEMA or item['step_index']!=step or item['frame_index']!=step+1 or item['context_sha256']!=context_sha or item['parent_receipt_sha256']!=parent:raise CommitIntegrityError('Broken contiguous receipt/source chain')
        payload=(root/item['payload']).resolve()
        if not payload.is_relative_to(root) or not payload.is_file() or sha(payload)!=item['payload_sha256']:raise CommitIntegrityError('Committed payload missing or checksum differs')
        raw=torch.load(payload,map_location='cpu',weights_only=True)
        expected={'observation','image_labels'} if step<0 else {'observation','image_labels','actions','rewards'}
        if set(raw)!=expected:raise CommitIntegrityError('Unknown public payload fields')
        obs=_public(raw['observation'],context['image_size']);labels=_labels(raw['image_labels'])
        if step<0:
            if item['initial_checks_passed'] is not True or abs(item['sim_time_s']-time_value)>1e-9:raise CommitIntegrityError('Invalid committed initial checks/time')
        else:
            try:
                qa=CompleteControlQA(**item['quality']);qa.validate(context,time_value)
                action,reward=_transition(raw['actions'],raw['rewards'],obs)
            except (CommitRejected,TypeError) as exc:raise CommitIntegrityError('Committed control violates public transaction contract') from exc
            time_value=qa.sim_time_end_s;steps.append(dict(step_index=step,actions=action,rewards=reward,receipt_sha256=sha(receipt)))
        if frames and set(labels)!=set(frames[0]['image_labels']):raise CommitIntegrityError('Committed label schema changes')
        frames.append(dict(observation=obs,image_labels=labels));parent=sha(receipt)
    receipt_count=len(list(root.glob('step-*.json')))
    if receipt_count!=len(steps):raise CommitIntegrityError('Noncontiguous later receipt exists after gap')
    return dict(context=context,context_sha256=context_sha,frames=frames,steps=steps,
        committed_transitions=len(steps),observed_frames=len(frames),last_receipt_sha256=parent,
        target_transition_count=context['target_transitions'],capture_is_prefix=len(steps)<context['target_transitions'],
        needs_data=len(steps)<1,uncommitted_temporary_files=[p.name for p in root.iterdir() if '.pending-' in p.name],
        episode_success_or_completion_inferred=False)


def export_public_prefix(directory,destination,*,expected_source_hashes=None):
    recovered=recover_committed_prefix(directory,expected_source_hashes=expected_source_hashes)
    if recovered['needs_data']:raise CommitRejected('At least one real completed safe transition is needed; no padding')
    frames=recovered['frames'];steps=recovered['steps']
    raw=dict(observations={k:torch.cat([f['observation'][k] for f in frames],0) for k in frames[0]['observation']},
        actions=torch.cat([s['actions'] for s in steps],0),rewards=torch.cat([s['rewards'] for s in steps],0),
        labels={k:torch.cat([f['image_labels'][k] for f in frames],0) for k in frames[0]['image_labels']})
    validate_shard(raw,recovered['context']['image_size'])
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    _atomic(destination,lambda stream:torch.save(raw,stream))
    report={k:v for k,v in recovered.items() if k not in ('frames','steps')}
    report.update(exported_public_shard=str(destination),exported_sha256=sha(destination),
        original_failure_trace_untouched=True,QA_is_offline_curation_only=True)
    _json(destination.with_suffix(destination.suffix+'.provenance.json'),report)
    return report
