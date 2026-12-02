"""Compare exact public belief inputs across reference/accelerated GPU and CPU.

No SDK is started and no environment action or optimizer update is performed.
GPU execution requires the inherited exclusive native GPU lease.
"""
import argparse,os,sys,json,time,traceback,dataclasses,importlib
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['gpu','cpu'],required=True)
a=parser.parse_args()
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
if a.mode=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
torch.set_num_threads(1)
D=Path(__file__).resolve().parent
S=D.parent/'fixed10-matched-evaluation-v3-measurement-tolerance'
plan=json.loads((S/'jobs/M0-H5-U10/plan.json').read_text())
sys.path[:0]=[str(Path(plan['package']['path'])),str(S)]
from diagnostic_policy import DiagnosticPolicy
from evaluation_io_resilience_v2 import write_json
report=dict(scope='Untimed numerical execution audit, no task actions or training',mode=a.mode,
            checkpoint=plan['checkpoint'],cases=[],public_belief_only=True)
status=D/('PARITY_'+a.mode.upper()+'_STATUS.json')
result=D/('PARITY_'+a.mode.upper()+'.json')
def save(phase,**kw):
    write_json(status,dict(phase=phase,pid=os.getpid(),epoch=time.time(),**kw),essential=False)
    write_json(result,report,essential=True)
def small(value):
    if torch.is_tensor(value):
        return value.detach().cpu().tolist() if value.numel()<=160 else dict(shape=list(value.shape),finite=bool(torch.isfinite(value).all()))
    if isinstance(value,dict):
        return {k:small(v) for k,v in value.items() if any(t in k for t in ['valid','feasib','violat','metric','flag','energy','guard','maximum','finite','bound','mode','substep'])}
    return value if isinstance(value,(bool,int,float,str,type(None))) else str(type(value))
def audit(physics):
    names=['_valid_during_step','last_position_audit','last_load_aware_residual_audit','last_integrated_physics_audit','last_step_diagnostic']
    out={k:small(getattr(physics,k,None)) for k in names}
    ctx=getattr(physics,'_position_context',{})
    out['actuator_input']={k:small(ctx.get(k)) for k in ['kinematic_error_m','input_valid','q_before','q_free','lo','hi']}
    out['numerics']=physics._adaptive_numerical_stats['attempts'][-1:]
    return out
try:
    if a.mode=='gpu':
        import fcntl
        fd=int(os.environ['QAWM_DEVELOPMENT_LEASE_FD']);actual=os.fstat(fd);expected=os.stat(plan['native_queue_lock'])
        assert (actual.st_dev,actual.st_ino)==(expected.st_dev,expected.st_ino)
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    device='cuda:0' if a.mode=='gpu' else 'cpu'
    plan['inference_backend']='cudagraph' if a.mode=='gpu' else 'tensor'
    save('loading_exact_frozen_full_model')
    policy=DiagnosticPolicy(plan,device=device);model=policy.model
    report['parameters']=sum(p.numel() for p in model.parameters())
    report['torch']=dict(version=torch.__version__,allow_tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                         allow_tf32_cudnn=torch.backends.cudnn.allow_tf32,float32_matmul_precision=torch.get_float32_matmul_precision())
    if a.mode=='gpu':
        history=S/'jobs/M0-H5-U10/seed2026112101';previous=None;policy.reset(2026112101)
        for path in sorted(history.glob('public-observation-*.pt')):
            frame=int(path.stem.split('-')[-1]);save('rebuilding_same_public_history_on_GPU',frame=frame)
            raw=torch.load(path,map_location='cpu',weights_only=True)
            o=policy.PublicObservation.from_dict({k:v.to(device) for k,v in raw.items()},512)
            policy._observability.update(o)
            with torch.no_grad():b=model.observe(o,previous,initial_velocity_is_known_zero=previous is None)
            previous=b
        assert frame==42
        calls=[json.loads(v) for v in (history/'public-policy-calls.jsonl').read_text().splitlines()]
        bank=calls[-1]['planning_record']['bounded_search_restart']['banks'][1]['record']['iterations'][0]['proposals']
        mixed=torch.tensor(bank,device=device)
        assert not bool(mixed[0].abs().any())
        fixture=dict(belief_module=type(b).__module__,belief_class=type(b).__name__,
            physical_module=type(b.physical).__module__,physical_class=type(b.physical).__name__,
            belief={f.name:getattr(b,f.name).detach().cpu().clone() if torch.is_tensor(getattr(b,f.name)) else None
                    for f in dataclasses.fields(b) if f.name!='physical'},
            physical={f.name:getattr(b.physical,f.name).detach().cpu().clone() if torch.is_tensor(getattr(b.physical,f.name)) else getattr(b.physical,f.name)
                      for f in dataclasses.fields(b.physical)},mixed_actions=mixed.detach().cpu(),checkpoint=plan['checkpoint'])
        torch.save(fixture,D/'EXACT_GPU_PUBLIC_BELIEF.pt')
        reference=policy._reference_physics;accelerated=model.physics
        cases=[('reference_B1_zero',reference,1,False),('accelerated_B1_zero',accelerated,1,False),
               ('reference_B16_zero',reference,16,False),('accelerated_B16_zero',accelerated,16,False),
               ('reference_B16_recorded_bank',reference,16,True),('accelerated_B16_recorded_bank',accelerated,16,True)]
    else:
        fixture=torch.load(D/'EXACT_GPU_PUBLIC_BELIEF.pt',map_location='cpu',weights_only=True)
        assert fixture['checkpoint']==plan['checkpoint']
        assert fixture['belief_module'] in ['full_model','world_prior_observer'] and fixture['physical_module']=='continuous_position'
        initial=torch.load(S/'jobs/M0-H5-U10/seed2026112101/public-observation-000.pt',map_location='cpu',weights_only=True)
        with torch.no_grad():prototype=model.observe(policy.PublicObservation.from_dict(initial,512),None,initial_velocity_is_known_zero=True)
        bcls=type(prototype);pcls=type(prototype.physical)
        assert {f.name for f in dataclasses.fields(prototype)}==set(fixture['belief'])|{'physical'}
        b=bcls(physical=pcls(**fixture['physical']),**fixture['belief'])
        mixed=fixture['mixed_actions'];o=None
        raw=torch.load(S/'jobs/M0-H5-U10/seed2026112101/public-observation-042.pt',map_location='cpu',weights_only=True)
        policy._observability.update(policy.PublicObservation.from_dict(raw,512))
        cases=[('tensor_B1_zero',model.physics,1,False),('tensor_B16_recorded_bank',model.physics,16,True)]
    report['identical_input_state']={k:small(getattr(b.physical,k)) for k in ['object_position_m','object_quaternion_wxyz','object_velocity_m_s','finger_joint_position_m']}
    report['input_confidence']=small(b.object_confidence)
    for label,physics,B,use_mixed in cases:
        model.physics=physics;save('one_control_comparison',case=label)
        actions=mixed[:,:1].clone() if use_mixed else torch.zeros(B,1,5,device=device)
        start=time.perf_counter()
        with torch.no_grad():pred=model.imagine(b.repeat_interleave(B),actions,mode='hybrid')
        if a.mode=='gpu':torch.cuda.synchronize()
        report['cases'].append(dict(label=label,validity=small(pred.step_validity),position_m=small(pred.object_position_m),
            wall_s_diagnostic_only=time.perf_counter()-start,audit=audit(physics)))
        save('case_recorded',case=label)
    save('complete')
except BaseException as error:
    save('failed',error=repr(error),traceback=traceback.format_exc());raise
