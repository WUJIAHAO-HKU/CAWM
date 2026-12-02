"""Record the first physical failure on frozen, public TRAIN contact windows.

No optimization, simulator truth, future RGB input, fallback actions or changed
physical constraints. This is an instrumented H1 replay, not a latency result.
"""
from pathlib import Path
import hashlib,json,os,sys,time,traceback,types
import torch

ROOT=Path(__file__).resolve().parent.parent
I=ROOT/'inputs';OUT=ROOT/'probe';OUT.mkdir(exist_ok=False)
S=ROOT.parent.parent
status=dict(phase='setup',pid=os.getpid(),optimizer_updates=0,formal_result=False)
started=time.time()
def save(**values):
    status.update(values,epoch=time.time(),elapsed_s=time.time()-started)
    p=OUT/'status.json';tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(status,indent=2)+'\n');tmp.replace(p)
def host(value):
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:host(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [host(v) for v in value]
    if isinstance(value,(str,int,float,bool,type(None))):return value
    return repr(value)
def row(value,index,batch):
    if torch.is_tensor(value):
        return host(value[index] if value.ndim and value.shape[0]==batch else value)
    if isinstance(value,dict):return {k:row(v,index,batch) for k,v in value.items()}
    return host(value)
save()
try:
    torch.set_num_threads(2);torch.manual_seed(0);device='cuda:0'
    metadata=json.loads((I/'BINDINGS.json').read_text())
    source=I/'source';runtime=I/'runtime';framework=S/'source-v4-kernel5'
    helpers=ROOT.parent/'geometry-deployment-v1/package'
    sys.path[:0]=[str(source),str(runtime),str(framework),str(helpers)]
    for p,expected in [(source/'source-manifest.json',metadata['source_manifest_sha256']),
                       (runtime/'source-manifest.json',metadata['runtime_manifest_sha256']),
                       (I/'checkpoint.pt',metadata['checkpoint_sha256'])]:
        if hashlib.sha256(p.read_bytes()).hexdigest()!=expected:raise ValueError('Frozen input changed:'+str(p))
    from full_model import restore_full_model
    from joint_data import PublicJointEpisodes
    from joint_objective import batch_windows,observation_at
    from exact_repair_exit import install as install_repair
    from exact_geometry_execution import install as install_geometry
    payload=torch.load(I/'checkpoint.pt',map_location='cpu',weights_only=True)
    model=restore_full_model(payload,runtime_path=str(runtime),runtime_sha256=metadata['runtime_manifest_sha256'],device=device,backend='cudagraph').eval()
    model.training_abort_on_invalid_chain=False
    install_repair(model.physics);install_geometry(model,capture=True)
    bindings={}
    for name,b in metadata['bindings'].items():
        p=I/Path(b['path']).relative_to(Path(metadata['source_root']))
        if not p.resolve().is_relative_to(I.resolve()):raise ValueError('Escaped input bundle')
        bindings[name]=dict(path=str(p),sha256=b['sha256'])
    b=bindings
    data=PublicJointEpisodes(b['dataset']['path'],b['dataset']['sha256'],b['labels']['path'],b['labels']['sha256'],
        b['quality']['path'],b['quality']['sha256'],events=b['events']['path'],event_sha=b['events']['sha256'])
    chosen=[];rows=[]
    for episode_index,start in data.windows('train',3,10):
        episode=data.episodes[episode_index];frame=start+3;events=episode['events']
        weak=((events['attachment_target'][frame:frame+10]>=.5)&(events['attachment_mask'][frame:frame+10]>0)).any()
        if bool(weak):
            if episode['entry']['split']!='train':raise ValueError('TRAIN only')
            chosen.append((episode,start));rows.append(dict(episode_id=episode['entry']['episode_id'],start=start))
    if not chosen:raise ValueError('No weak contact-support windows in frozen TRAIN bundle')
    batch=len(chosen);window=batch_windows(chosen,3,1);belief=None
    save(phase='public_past_history',rows=rows,batch=batch,parent_phase_updates=payload['resume']['phase_updates'],checkpoint_sha256=metadata['checkpoint_sha256'])
    with torch.no_grad():
        for frame in range(4):belief=model.observe(observation_at(window,frame,device),belief)
        ready=belief.geometry_valid.all(-1)&belief.velocity_valid.reshape(-1)
        if not bool(ready.all()):raise ValueError('A previously ready contact window is no longer neural ready')
        from full_model import InvalidPhysicalTrainingChain
        from early_failed_training_windows import install as install_early
        calls=dict(microsteps=0)
        original=model.physics._velocity_solve
        def counted(self,*args,**kwargs):
            calls['microsteps']+=1
            return original(*args,**kwargs)
        model.physics._velocity_solve=types.MethodType(counted,model.physics)
        actions=window['raw']['actions'][3:4].transpose(0,1).to(device)
        records=[]
        for name in ['reference','early']:
            if name=='early':install_early(model,OUT)
            model.training_abort_on_invalid_chain=True
            calls['microsteps']=0;torch.cuda.synchronize();tick=time.monotonic();error=None
            try:prediction=model.imagine(belief,actions)
            except InvalidPhysicalTrainingChain as caught:error=caught
            torch.cuda.synchronize()
            if error is None:raise RuntimeError('Frozen known-invalid12-window batch unexpectedly passed')
            records.append(dict(name=name,microsteps=calls['microsteps'],wall_s=time.monotonic()-tick,validity=error.validity,partial=getattr(model,'_early_training_last_failure',None)))
        failed_old={i for i,v in enumerate(records[0]['validity'][-1]) if not v}
        failed_new={i for i,v in enumerate(records[1]['validity'][-1]) if not v}
        if not failed_new or not failed_new.issubset(failed_old):raise RuntimeError('Early rejection invented a failed row')
        partial=records[1]['partial']
        if partial is None or partial['computed_complete_controls']!=0 or records[1]['microsteps']>=records[0]['microsteps']:raise RuntimeError('Partial-control accounting or compute avoidance failed')
    save(phase='complete',records=records,partial_microsteps=records[1]['microsteps'],reference_microsteps=records[0]['microsteps'],partial_true_rows_not_claimed_full_valid=True,optimizer_updates=0,formal_result=False,scope='Rejected-window computation count comparison; not deployed planning latency')
except BaseException as error:
    save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
