"""Same-model/same-belief grad-mode and local-coordinate contact replay."""
import argparse,json,time,os,sys,traceback,gc
from pathlib import Path
from dataclasses import replace
import torch
p=argparse.ArgumentParser()
for n in ['model-source','runtime','output']:p.add_argument('--'+n,required=True)
p.add_argument('--horizon',type=int,required=True);a=p.parse_args()
out=Path(a.output);out.mkdir(exist_ok=True);root=out.parent;I=root/'inputs';started=time.time()
state=dict(phase='setup',pid=os.getpid(),optimizer_updates=0,formal=False,H=1,batch=4)
def save(**v):
    state.update(v,epoch=time.time(),elapsed_s=time.time()-started)
    p=out/'status.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(state,indent=2)+'\n');q.replace(p)
def cpu(x):
    if torch.is_tensor(x):return x.detach().cpu().clone()
    if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
    return x
save()
class StopAtFailure(RuntimeError):pass
try:
    torch.set_num_threads(2);torch.manual_seed(0)
    M=json.loads((I/'BINDINGS.json').read_text());payload=torch.load(I/'checkpoint.pt',map_location='cpu',weights_only=True)
    from full_model import restore_full_model
    from joint_data import PublicJointEpisodes
    from joint_objective import batch_windows,frame_context
    from contact_local_coordinates_candidate import install as install_local
    model=restore_full_model(payload,runtime_path=a.runtime,runtime_sha256=M['runtime_manifest_sha256'],device='cuda:0',backend='tensor').train()
    model.training_abort_on_invalid_chain=False
    b={k:dict(path=str(I/Path(v['path']).relative_to(Path(M['source_root']))),sha256=v['sha256']) for k,v in M['bindings'].items()}
    data=PublicJointEpisodes(b['dataset']['path'],b['dataset']['sha256'],b['labels']['path'],b['labels']['sha256'],b['quality']['path'],b['quality']['sha256'],events=b['events']['path'],event_sha=b['events']['sha256'])
    episodes={str(e['entry']['episode_id']):e for e in data.episodes}
    keys=[('2026111401',1),('2026111402',1),('2026111402',2),('2026111404',0)]
    window=batch_windows([(episodes[e],s) for e,s in keys],3,1)
    save(phase='decode_same_B4',selected=keys)
    with torch.no_grad():inference,_,_,_=frame_context(model,window,3,3,'cuda:0')
    training,visual,_,_=frame_context(model,window,3,3,'cuda:0')
    delta={k:float((getattr(inference.physical,k)-getattr(training.physical,k)).abs().max()) for k in ['object_position_m','object_quaternion_wxyz','object_velocity_m_s','finger_tip_m']}
    torch.save(dict(inference_physical={k:cpu(getattr(inference.physical,k)) for k in inference.physical.__dataclass_fields__},training_physical={k:cpu(getattr(training.physical,k)) for k in training.physical.__dataclass_fields__}),out/'INITIAL_BELIEFS.pt')
    install_local(model.physics,enabled=False)
    original=model.physics._velocity_solve;records=[];current=None
    def velocity(self,*args,**kwargs):
        current['microsteps']+=1;result=original(*args,**kwargs)
        live=self.last_load_aware_solution_live
        flags=self._valid_during_step&self.last_position_audit['feasible']&live['valid']
        if not bool(flags.all()):
            current['first_failed_prefix']=flags.detach().cpu().tolist()
            current['failure']=cpu(dict(pressure=self.last_pressure_audit,residual=live,position=self.last_position_audit,
                input={k:getattr(args[0],k) for k in args[0].__dataclass_fields__}))
            raise StopAtFailure()
        return result
    import types
    model.physics._velocity_solve=types.MethodType(velocity,model.physics)
    actions=window['raw']['actions'][3:4].transpose(0,1).to('cuda:0')
    modes=[('inference_global',False,False,inference),('same_belief_noGrad_global',False,False,training.detach()),
           ('training_global',True,False,training),('same_belief_noGrad_local',False,True,training.detach()),('training_local',True,True,training)]
    for name,gradient,local,belief in modes:
        current=dict(mode=name,grad_enabled=gradient,local_coordinates=local,microsteps=0,complete_H1=False)
        model.physics._contact_local_coordinates_enabled=local
        save(phase=name,initial_neural_belief_difference=delta)
        try:
            with torch.set_grad_enabled(gradient):prediction=model.imagine(belief,actions)
            current['complete_H1']=bool(prediction.step_validity.all());current['step_validity']=prediction.step_validity.detach().cpu().tolist()
            current['prediction_positions']=cpu(prediction.object_position_m)
            del prediction
        except StopAtFailure:pass
        records.append(current);torch.save(records,out/'MODE_RECORDS.pt')
        save(last_completed_mode=name,completed_modes=[dict(mode=r['mode'],microsteps=r['microsteps'],complete_H1=r['complete_H1'],first_failed_prefix=r.get('first_failed_prefix')) for r in records])
        gc.collect()
    save(phase='complete',initial_neural_belief_difference=delta,optimizer_updates=0)
except BaseException as error:
    save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
