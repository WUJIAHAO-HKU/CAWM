"""Append-only records written at the actual model/environment call boundary."""
from pathlib import Path
import dataclasses,hashlib,json,os,time
import numpy as np

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=True).encode()
def file_binding(path):
    p=Path(path).resolve();return dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size)
def parameter_digest(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        a=p.detach().cpu().contiguous().numpy();h.update(name.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()

class Recorder:
    def __init__(self,root,manifest):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=False)
        self.seq=0;self.tail='0'*64;self.active_step=None;self.observation_id=None;self.rollout_ids=[];self.decision_id=None;self.observer_depth=0
        self.manifest=dict(manifest,record_schema='qawm-generation-chain-v8',capture_implementation=file_binding(__file__),created_unix=time.time())
        (self.root/'manifest.json').write_bytes(canonical(self.manifest))
        self.event('run_created',{'manifest':file_binding(self.root/'manifest.json')})
    def pack(self,obj,prefix,arrays):
        if hasattr(obj,'detach') and hasattr(obj,'cpu'):obj=obj.detach().cpu().numpy()
        if isinstance(obj,np.ndarray):
            name=prefix or 'array';a=np.ascontiguousarray(obj);arrays[name]=a
            return dict(array=name,dtype=str(a.dtype),shape=list(a.shape),sha256=hashlib.sha256(a.tobytes()).hexdigest())
        if isinstance(obj,np.generic):return obj.item()
        if dataclasses.is_dataclass(obj):return {f.name:self.pack(getattr(obj,f.name),prefix+'/'+f.name,arrays) for f in dataclasses.fields(obj)}
        if isinstance(obj,dict):return {str(k):self.pack(v,prefix+'/'+str(k),arrays) for k,v in obj.items()}
        if isinstance(obj,(list,tuple)):return [self.pack(v,prefix+'/'+str(i),arrays) for i,v in enumerate(obj)]
        if obj is None or isinstance(obj,(str,int,float,bool)):return obj
        # Reject silent loss of scientific data rather than writing repr placeholders.
        raise TypeError('Unsupported record field '+prefix+': '+str(type(obj)))
    def event(self,kind,data,parents=None):
        arrays={};body=self.pack(data,'',arrays);payload=None
        if arrays:
            name=f'payload-{self.seq:06d}.npz';p=self.root/name;np.savez_compressed(p,**arrays)
            payload=dict(path=name,sha256=sha(p),bytes=p.stat().st_size)
        row=dict(sequence=self.seq,event_id=f'{self.manifest["run_id"]}:{self.seq:06d}',kind=kind,
          control=self.active_step,previous_sha256=self.tail,parents=parents or [],data=body,payload=payload,unix=time.time())
        row['sha256']=hashlib.sha256(canonical(row)).hexdigest()
        with (self.root/'events.jsonl').open('ab') as f:f.write(canonical(row)+b'\n');f.flush();os.fsync(f.fileno())
        self.tail=row['sha256'];self.seq+=1;return row['event_id']
    def observation(self,observation,control,previous_environment=None):
        self.active_step=control;self.rollout_ids=[]
        self.observation_id=self.event('public_observation',observation,[previous_environment] if previous_environment else [])
        return self.observation_id
    def attach(self,policy):
        model=policy.model;self.initial_parameters=parameter_digest(model)
        self.event('loaded_model',dict(checkpoint=self.manifest['checkpoint'],parameter_digest=self.initial_parameters,
          parameter_count=sum(p.numel() for p in model.parameters()),model_class=type(model).__name__))
        original_observe=model.observe;original_imagine=model.imagine
        def observe(*args,**kwargs):
            self.observer_depth+=1
            try:result=original_observe(*args,**kwargs)
            finally:self.observer_depth-=1
            if not self.observer_depth:self.event('posterior_belief',result,[self.observation_id] if self.observation_id else [])
            return result
        def imagine(belief,actions,*args,**kwargs):
            phase='observation_prior' if self.observer_depth else 'planning'
            start=time.perf_counter()
            try:
                pred=original_imagine(belief,actions,*args,**kwargs)
                fields=('object_position_m','object_velocity_m_s','object_quaternion_wxyz','object_angular_velocity_rad_s',
                  'contact_probability','event_probability','event_logits','reward','uncertainty','residual_impulse','feasible','step_validity')
                out={k:getattr(pred,k) for k in fields if hasattr(pred,k)}
                profile=getattr(getattr(model,'_precision_state',None),'profile','FP32')
                eid=self.event('world_model_rollout',dict(actions=actions,prediction=out,elapsed_seconds=time.perf_counter()-start,
                  precision=profile,phase=phase,kwargs=kwargs),[self.observation_id] if self.observation_id else [])
                if phase=='planning':self.rollout_ids.append(eid)
                return pred
            except Exception as ex:
                self.event('rollout_error',dict(actions=actions,phase=phase,error=repr(ex)),[self.observation_id] if self.observation_id else [])
                raise
        model.observe=observe;model.imagine=imagine
    def decision(self,action,planner_record,rng=None):
        self.decision_id=self.event('policy_decision',dict(action=action,planner_record=planner_record,generator_state_after=rng),
          [self.observation_id]+self.rollout_ids)
        return self.decision_id
    def environment(self,action,after_observation,diagnostic,physics_ticks=None):
        return self.event('environment_transition',dict(executed_action=action,next_public_observation=after_observation,
          private_endpoint_diagnostic=diagnostic,physics_ticks=physics_ticks),[self.decision_id])
    def seal(self,policy,result):
        digest=parameter_digest(policy.model) if policy else None
        if policy and digest!=self.initial_parameters:raise RuntimeError('Frozen model parameters changed during evaluation')
        self.event('run_end',dict(result=result,final_parameter_digest=digest))
        (self.root/'result.json').write_bytes(canonical(dict(result,events=self.seq,chain_tail=self.tail)))

def unpack_record(root,row):
    data={}
    if row['payload']:
        with np.load(Path(root)/row['payload']['path'],allow_pickle=False) as f:data={k:f[k] for k in f.files}
    def unpack(x):
        if isinstance(x,dict):
            if set(x)=={'array','dtype','shape','sha256'}:return data[x['array']]
            return {k:unpack(v) for k,v in x.items()}
        if isinstance(x,list):return [unpack(v) for v in x]
        return x
    return unpack(row['data'])
