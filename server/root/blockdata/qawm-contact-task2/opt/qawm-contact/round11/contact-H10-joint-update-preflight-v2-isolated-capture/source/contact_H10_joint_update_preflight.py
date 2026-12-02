"""One complete B4/H10 joint update on repaired, frozen public TRAIN windows.

This intentionally uses an intermediate H1 checkpoint and is DEVELOPMENT only.
It does not replace the formal H1/H5/H10 curriculum or qualify native success.
Saved-tensor CPU offload preserves tensor values and the complete computation.
"""
import argparse,hashlib,json,os,sys,time,traceback
from pathlib import Path
import torch

p=argparse.ArgumentParser()
p.add_argument('--model-source',required=True);p.add_argument('--runtime',required=True)
p.add_argument('--output',required=True);p.add_argument('--horizon',type=int,required=True)
a=p.parse_args();out=Path(a.output);out.mkdir(exist_ok=True)
root=out.parent;I=root/'inputs';started=time.time()
status=dict(phase='setup',pid=os.getpid(),formal=False,actual_optimizer_updates=0,H=10,effective_batch=4,
    uses_full_architecture=True,saved_tensor_execution='CPU offload without dtype change')
def save(**values):
    status.update(values,epoch=time.time(),elapsed_s=time.time()-started)
    f=out/'status.json';temp=f.with_suffix('.tmp');temp.write_text(json.dumps(status,indent=2)+'\n');temp.replace(f)
save()
try:
    torch.set_num_threads(2);torch.manual_seed(0)
    from raw_graph_ad import CanonicalGraphAD
    inputs=tuple(torch.randn(4,3,device='cuda:0',requires_grad=True) for _ in range(9))
    def primitive(*v):return ((v[0]+v[1]*v[2]).tanh()+v[3]*v[4]+v[5]+v[6]+v[7]+v[8],)
    handle=CanonicalGraphAD(primitive,.0005)
    with torch.autograd.graph.save_on_cpu(pin_memory=True):
        observed=handle(*inputs,.0005)[0];reference=primitive(*inputs,.0005)[0]
        gradient=torch.autograd.grad(observed.sum(),inputs,retain_graph=True)
        expected=torch.autograd.grad(reference.sum(),inputs)
    if not torch.equal(observed,reference) or not all(torch.allclose(g,e,rtol=1e-6,atol=1e-7) for g,e in zip(gradient,expected)):
        raise RuntimeError('CUDAgraph/outer CPU-offload scope numerical check failed')
    save(capture_offload_primitive_forward_and_VJP_passed=True)
    del inputs,observed,reference,gradient,expected,handle
    torch.manual_seed(0)

    metadata=json.loads((I/'BINDINGS.json').read_text())
    if a.horizon!=10:raise ValueError('Full H10 preflight')
    from full_model import restore_full_model
    from joint_data import PublicJointEpisodes
    from joint_objective import batch_windows,full_joint_objective,DEFAULT_WEIGHTS
    from training_recipe import phase_hyperparameters
    payload=torch.load(I/'checkpoint.pt',map_location='cpu',weights_only=True)
    if hashlib.sha256((I/'checkpoint.pt').read_bytes()).hexdigest()!=metadata['checkpoint_sha256']:
        raise ValueError('Frozen preflight checkpoint changed')
    model=restore_full_model(payload,runtime_path=a.runtime,runtime_sha256=metadata['runtime_manifest_sha256'],device='cuda:0',backend='tensor').train()
    for parameter in model.parameters():parameter.requires_grad_(True)
    if sum(x.numel() for x in model.parameters())!=1098888:raise ValueError('Complete model required')
    b={}
    for name,value in metadata['bindings'].items():
        path=I/Path(value['path']).relative_to(Path(metadata['source_root']))
        if not path.resolve().is_relative_to(I.resolve()):raise ValueError('Input path escaped bundle')
        b[name]=dict(path=str(path),sha256=value['sha256'])
    data=PublicJointEpisodes(b['dataset']['path'],b['dataset']['sha256'],b['labels']['path'],b['labels']['sha256'],
        b['quality']['path'],b['quality']['sha256'],events=b['events']['path'],event_sha=b['events']['sha256'],
        reward_sidecar=b['rewards']['path'],reward_sha=b['rewards']['sha256'])
    episodes={str(e['entry']['episode_id']):e for e in data.episodes}
    keys=[('2026111401',1),('2026111402',1),('2026111402',2),('2026111404',0)]
    selected=[(episodes[e],s) for e,s in keys]
    if any(e['entry']['split']!='train' for e,s in selected):raise ValueError('TRAIN-only engineering preflight')
    hp=phase_hyperparameters(payload['training_protocol']['training_recipe'],'H10')
    prefix=('vision.','visibility_head.','orientation_head.','node_roi_project.','edge_roi_project.')
    optimizer=torch.optim.AdamW([
        dict(params=[v for n,v in model.named_parameters() if n.startswith(prefix)],lr=hp['vision_learning_rate']),
        dict(params=[v for n,v in model.named_parameters() if not n.startswith(prefix)],lr=hp['other_learning_rate'])],weight_decay=hp['weight_decay'])
    window=batch_windows(selected,3,10);weights=DEFAULT_WEIGHTS.copy();weights['raw_neural_CAD_nonpenetration']=1.
    save(phase='complete_B4_H10_forward',selected=[dict(episode_id=e,start=s) for e,s in keys],
        parent_phase_updates=payload['resume']['phase_updates'],checkpoint_sha256=metadata['checkpoint_sha256'],
        optimizer='Fresh preflight AdamW with the declared H10 hyperparameters; not a formal continuation',
        logical_parameters=sum(x.numel() for x in model.parameters()),hyperparameters=hp)
    with torch.autograd.graph.save_on_cpu(pin_memory=True):
        loss,prediction,stats=full_joint_objective(model,window,0,3,10,'cuda:0',weights)
    if loss is None:raise RuntimeError('Selected complete contact windows failed joint objective:'+str(stats))
    if not bool(prediction.step_validity.all()):raise RuntimeError('Partial physics cannot count as H10')
    if not bool(torch.isfinite(loss)):raise RuntimeError('Nonfinite complete joint objective')
    torch.cuda.synchronize();save(phase='complete_B4_H10_backward',loss=float(loss.detach()),stats=stats)
    loss.backward();torch.cuda.synchronize()
    evidence={};before={n:v.detach().clone() for n,v in model.named_parameters()}
    for name,value in model.named_parameters():
        if value.grad is not None and not bool(torch.isfinite(value.grad).all()):raise RuntimeError('Nonfinite gradient:'+name)
        group=evidence.setdefault(name.split('.')[0],dict(tensors=0,nonzero_gradient_tensors=0,changed_tensors=0))
        group['tensors']+=1
        group['nonzero_gradient_tensors']+=int(value.grad is not None and bool(value.grad.abs().max()>0))
    if len(evidence)!=18 or any(x['nonzero_gradient_tensors']==0 for x in evidence.values()):
        raise RuntimeError('Complete joint update requires finite nonzero gradients in all18 active learned groups:'+str(evidence))
    torch.nn.utils.clip_grad_norm_(model.parameters(),payload['training_protocol']['training_recipe']['gradient_clip_norm'])
    optimizer.step();optimizer.zero_grad(set_to_none=True)
    for name,value in model.named_parameters():evidence[name.split('.')[0]]['changed_tensors']+=int(not torch.equal(before[name],value.detach()))
    model.optimizer_steps.add_(1);model.world_optimizer_steps.add_(1)
    counts=dict(payload['resume']['phase_updates']);counts['H10']+=1
    result=dict(payload,state_dict=model.state_dict(),training_protocol=dict(payload['training_protocol'],formal=False,
        experiment_scope='Single repaired-contact complete B4 H10 DEVELOPMENT update from intermediate H1 checkpoint; formal curriculum incomplete'),
        resume=dict(phase_key='H10-development-preflight',phase_updates=counts),development_joint_preflight=dict(evidence=evidence,actual_optimizer_updates=1,selected=keys),optimizer=optimizer.state_dict())
    temp=out/'development-checkpoint.pt.tmp';torch.save(result,temp);temp.replace(out/'development-checkpoint.pt')
    save(phase='complete',actual_optimizer_updates=1,development_phase_updates=counts,evidence=evidence,
        checkpoint_sha256=hashlib.sha256((out/'development-checkpoint.pt').read_bytes()).hexdigest(),
        peak_allocated_GPU_bytes=torch.cuda.max_memory_allocated(),formal=False,native_success_claimed=False)
except BaseException as error:
    save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
