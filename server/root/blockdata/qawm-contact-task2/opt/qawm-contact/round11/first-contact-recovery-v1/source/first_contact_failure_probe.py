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
    from coupled_friction_completion_candidate import install as install_recovery
    recovery=install_recovery(model)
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
        import load_aware_step
        projector_factory=load_aware_step.make_normal_projector
        original_velocity=model.physics._velocity_solve
        counter=0;projection_failures={};physical_failures={}
        def checked_projector(**geometry):
            original=projector_factory(**geometry)
            def project(v,w,normal_load):
                result=original(v,w,normal_load);project.last_audit=original.last_audit
                for index in (~result[3]).nonzero(as_tuple=False).flatten().cpu().tolist():
                    if index not in projection_failures:
                        projection_failures[index]=dict(row=rows[index],microstep=counter,
                            input=row(dict(velocity=v,omega=w,normal_load=normal_load,**geometry),index,batch),
                            output=row(dict(velocity=result[0],omega=result[1],added=result[2],audit=original.last_audit),index,batch))
                return result
            project.last_audit=None
            return project
        load_aware_step.make_normal_projector=checked_projector
        def checked_velocity(self,state,dt,attraction):
            global counter
            counter+=1
            before={k:(getattr(state,k).detach().clone() if torch.is_tensor(getattr(state,k)) else getattr(state,k)) for k in state.__dataclass_fields__}
            result=original_velocity(state,dt,attraction)
            live=self.last_load_aware_solution_live
            for index in (~live['valid']).nonzero(as_tuple=False).flatten().cpu().tolist():
                if index not in physical_failures:
                    physical_failures[index]=dict(row=rows[index],microstep=counter,dt=dt,
                        input=row(before,index,batch),baseline=row(self.last_pressure_audit,index,batch),
                        contacts=row(self.last_contact_solution_live,index,batch),
                        residual=row(live,index,batch),accumulated_audit=row(self.last_load_aware_residual_audit,index,batch))
            return result
        model.physics._velocity_solve=types.MethodType(checked_velocity,model.physics)
        save(phase='instrumented_full_H1',neural_ready=int(ready.sum()))
        actions=window['raw']['actions'][3:4].transpose(0,1).to(device)
        prediction=model.imagine(belief,actions)
        torch.cuda.synchronize()
        torch.save(dict(rows=rows,first_projection_failures=projection_failures,first_residual_failures=physical_failures,
            cfg=host(vars(model.physics.cfg)),step_validity=host(prediction.step_validity)),OUT/'FIRST_FAILURES.pt')
    save(phase='complete',physics_microsteps=counter,recovery=recovery,first_projection_failure_rows=len(projection_failures),
        first_residual_failure_rows=len(physical_failures),step_validity=host(prediction.step_validity).tolist(),
        source='past dual RGB and declared robot/calibration only',future_RGB_input=False,
        architecture_or_physical_constraints_changed=False)
except BaseException as error:
    save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
