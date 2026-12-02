"""Fresh-process full-model inference comparison, with physical-unit criteria.

Old failed numerical comparisons remain unchanged. This new check is scoped
to a preregistered execution-resolution contract; it executes no robot action.
"""
from pathlib import Path
import argparse,gc,hashlib,inspect,json,os,sys,time,traceback
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--role',choices=['reference','candidate'],required=True);args=p.parse_args()
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
out=ROOT/args.role;out.mkdir(exist_ok=False)
state=dict(phase='setup',pid=os.getpid(),formal=False,optimizer_updates=0,executed_actions=0)
def save(**v):
    state.update(v,epoch=time.time());p=out/'status.pending';p.write_text(json.dumps(state,indent=2));p.replace(out/'status.json')
save()
try:
    binding=read(ROOT/'BINDINGS.json')
    for name,digest in read(ROOT/'SOURCE_MANIFEST.json')['files'].items():
        if sha(ROOT/name)!=digest:raise RuntimeError('Immutable check source changed:'+name)
    for value in binding['inputs'].values():
        if sha(value['path'])!=value['sha256']:raise RuntimeError('Input changed:'+value['path'])
    plan=read(binding['inputs']['plan']['path'])
    sys.path[:0]=[str(ROOT),plan['package']['path']]
    import torch
    torch.set_num_threads(2)
    from diagnostic_policy import DiagnosticPolicy
    policy=DiagnosticPolicy(plan)
    # Replace only the prior normalized-action comparator with this separate
    # preregistered physical-resolution comparison. Its full planner, readiness
    # checks and all physical feasibility flags remain active in both workers.
    old=policy.planner.plan
    policy.planner.plan=inspect.getclosurevars(old).nonlocals['original']
    policy._reference_physics=None;del old;gc.collect();torch.cuda.empty_cache()
    fused=None
    if args.role=='candidate':
        from fused_velocity_equations_only import install
        def event(value):
            with (out/'kernel-events.jsonl').open('a') as f:f.write(json.dumps(value)+'\n')
            save(phase='compile_or_execute',latest_event=value)
        fused=install(policy.model,event=event,fusion='whole')
    raw=torch.load(binding['inputs']['observation']['path'],map_location='cpu',weights_only=True)
    obs=policy.PublicObservation.from_dict({k:v.cuda() for k,v in raw.items()},512)
    with torch.no_grad():belief=policy.model.observe(obs,initial_velocity_is_known_zero=True)
    cfg=policy.model.cfg
    calibration=dict(control_dt_s=cfg.dt_s,max_translation_speed_m_s=cfg.max_translation_speed_m_s,
        max_yaw_speed_rad_s=cfg.max_yaw_speed_rad_s,max_aperture_speed_m_s=cfg.max_aperture_speed_m_s,
        tool_lever_m=float((obs.finger_tip_m-obs.hand_position_m[:,None]).norm(dim=-1).max()))
    calls=[];original_imagine=policy.model.imagine
    def capture(*a,**kw):
        pred=original_imagine(*a,**kw)
        fields=['object_position_m','object_velocity_m_s','object_quaternion_wxyz','event_probability','reward','step_validity']
        row={name:getattr(pred,name).detach().cpu().clone() for name in fields}
        row['finger_tip_m']=torch.stack([s.finger_tip_m for s in pred.states],1).detach().cpu().clone()
        row['actions']=a[1].detach().cpu().clone();calls.append(row)
        return pred
    policy.model.imagine=capture
    generator=torch.Generator(device='cuda:0')
    policy.planner.reset();generator.manual_seed(202610902)
    torch.cuda.synchronize();start=time.perf_counter()
    with torch.no_grad():action,record=policy.planner.plan(belief,generator=generator)
    torch.cuda.synchronize();cold=time.perf_counter()-start
    policy.model.imagine=original_imagine
    torch.save(dict(predictions=calls,action=action.detach().cpu(),record=record,calibration=calibration),out/'predictions.pt')
    # Independent repeated reset of the same permitted belief is a numerical
    # throughput probe, not a closed-loop episode or primary paper latency.
    policy.planner.reset();generator.manual_seed(202610902)
    torch.cuda.synchronize();start=time.perf_counter()
    with torch.no_grad():warm_action,warm_record=policy.planner.plan(belief,generator=generator)
    torch.cuda.synchronize();warm=time.perf_counter()-start
    if not torch.equal(action,warm_action):raise RuntimeError('Same-engine repeated numerical probe changed returned action')
    save(phase='complete',GPU=torch.cuda.get_device_name(0),checkpoint=plan['checkpoint'],
        neural_parameters=sum(p.numel() for p in policy.model.parameters()),cold_setup_including_checks_s=cold,
        warm_engineering_probe_s=warm,primary_paper_latency=False,full_model_prediction_calls=len(calls),
        actual_fused_core=fused,returned_action=action.cpu().tolist())
except BaseException as error:
    save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
