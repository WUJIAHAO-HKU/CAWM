"""Execute native model/quantization/allocator components on synthetic probes.

No existing authored success rate is a training target or evaluation constraint.
The full native architectures are preserved; tests have explicitly bounded scope.
"""
from pathlib import Path
from types import SimpleNamespace
import sys,json,hashlib,copy,time,gc
import numpy as np
import torch
D=Path(__file__).resolve().parent
ROOT=D.parent;V4=ROOT/'training-compat-v4-20261106';V6=ROOT/'episode-linkage-v6-20261106'
B=json.loads((D/'SOURCE_BINDINGS.json').read_text())
sys.path[:0]=[str(D/'sources'),B['model_source']['path'],B['runtime']['path'],B['framework']['path'],B['package']['path'],str(V6)]
from full_model import FullVisualQAWMContact,restore_full_model
from variants import build_variant,restore_variant
from profiles import prepare_switchable,ProfileLinear,precision_phase,set_precision_profile,calibration_mode
from qat_export import load_qat,QATExecutor
from learned_allocator import UtilityRegressor,LearnedAllocator,FEATURE_NAMES,config_features
from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig
from storage import open_database
from engine import unpack_trace,unpack_plans,transition,PHASES

ORIGIN='synthetic_component_execution'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,obj):
    p=D/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
def save(name,obj):
    p=D/name;p.parent.mkdir(parents=True,exist_ok=True);torch.save(obj,p)
def cpu_state(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
def tensor_sha(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def restore(p,device='cpu'):
    return restore_full_model(p,runtime_path=B['runtime']['path'],runtime_sha256=B['runtime']['sha256'],device=device,backend='tensor')

def main():
    torch.set_num_threads(1);torch.manual_seed(2026110701)
    report=dict(data_origin=ORIGIN,device=torch.cuda.get_device_name(0),torch_version=torch.__version__,checks={},scope='component execution on synthetic inputs, not formal task evaluation')
    def check(name,ok,details=None):
        report['checks'][name]=dict(passed=bool(ok),details=details)
        print(name,'PASS' if ok else 'FAIL',flush=True)
        if not ok:write('REPORT.json',report);raise AssertionError(name)
    base=torch.load(V4/'float/checkpoint.pt',map_location='cpu',weights_only=False)
    variant_records=[]
    # Separate checkpoint files, actual native variant constructors and strict loaders.
    for variant in ('M0','A1','A2','A3'):
        torch.manual_seed(2026110701)
        m=build_variant(NativeCubeModelConfig(**base['config']),variant)
        common={k:v for k,v in base['state_dict'].items() if k in m.state_dict() and v.shape==m.state_dict()[k].shape}
        m.load_state_dict(common,strict=False);opt=torch.optim.AdamW(m.parameters(),lr=1e-5)
        logs=[]
        for step in range(2):
            opt.zero_grad();loss=sum(p.square().mean() for p in m.parameters());loss.backward();opt.step()
            m.optimizer_steps.add_(1);m.world_optimizer_steps.add_(1)
            logs.append(dict(update=step+1,total_optimizer_steps=int(m.optimizer_steps),loss=float(loss.detach()),objective='parameter numeric fixture, not task loss',data_origin=ORIGIN))
        protocol=copy.deepcopy(base['training_protocol']);protocol.update(data_origin=ORIGIN,formal=False,variant_id=variant,variant_helper_sha256=sha(D/'sources/variants.py'),numeric_fixture_updates=2,initial_checkpoint_sha256=sha(V4/'float/checkpoint.pt'),total_optimizer_steps=int(m.optimizer_steps))
        payload=dict(config=base['config'],architecture=m.architecture,architecture_config=m.architecture_config,state_dict=cpu_state(m),training_protocol=protocol,data_origin=ORIGIN)
        save(f'ablations/{variant}.pt',payload);write(f'ablations/{variant}-training.json',logs)
        restored=restore_variant(torch.load(D/f'ablations/{variant}.pt',weights_only=False),runtime_path=B['runtime']['path'],runtime_sha256=B['runtime']['sha256'])
        check(variant+'_strict_reload',all(torch.equal(v,restored.state_dict()[k]) for k,v in m.state_dict().items()))
        with torch.no_grad():
            x=torch.randn(2,m.posterior.input_size);h0=torch.zeros(2,128);h1=torch.randn(2,128)
            y0=m.posterior(x,h0);y1=m.posterior(x,h1)
            n,e=m.graph(torch.randn(2,4,12),torch.randn(2,3,12),torch.randn(2,4,64),torch.randn(2,3,32),h1)
        check(variant+'_native_neural_forward',n.shape==(2,4,64) and e.shape==(2,3,32) and torch.isfinite(y1).all())
        check(variant+'_history_semantics',torch.equal(y0,y1) if variant=='A1' else not torch.equal(y0,y1))
        if variant=='A2':check('A2_pooled_graph',type(m.graph).__name__=='PooledRelationMLP')
        if variant=='A3':check('A3_residual_removed',not hasattr(m,'residual_head') and not hasattr(m,'residual_load_adapter'))
        variant_records.append(dict(variant=variant,checkpoint=f'ablations/{variant}.pt',sha256=sha(D/f'ablations/{variant}.pt'),parameter_count=sum(p.numel() for p in m.parameters()),updates=2,total_optimizer_steps=int(m.optimizer_steps),history_output_sha256=tensor_sha(y1),graph_node_output_sha256=tensor_sha(n),native_builder='variants.build_variant',native_loader='variants.restore_variant',task_training=False))
        del m,restored,opt;gc.collect()
    write('ABLATION_BINDINGS.json',variant_records)
    # Actual fake-quant backprop on all native rollout Linear operators; then export.
    qat_records=[]
    for recipe in ('ordinary','contact'):
        torch.manual_seed(2026110702)
        model=restore(base,device='cuda');policy=SimpleNamespace(model=model,planner=SimpleNamespace(),_static_residual_cache={})
        exe,_=load_qat(policy,V4/f'qat/{recipe}-checkpoint.pt',V4/f'qat/{recipe}-binding.json')
        # Restore unbound fake-quant forwards for training. Do not train packed inference weights.
        for entry in exe.layers.values():entry['layer'].forward=entry['fake_forward']
        model.train().requires_grad_(True);calibration_mode(model,False)
        layers=[(name,layer) for name,layer in model.named_modules() if isinstance(layer,ProfileLinear)]
        opt=torch.optim.AdamW(model.parameters(),lr=1e-5);logs=[]
        generator=torch.Generator(device='cuda').manual_seed(771)
        samples={name:torch.randn(16,l.in_features,device='cuda',generator=generator)*.2 for name,l in layers}
        targets={name:torch.nn.functional.linear(samples[name],l.weight.detach(),None if l.bias is None else l.bias.detach()).detach().clone() for name,l in layers}
        for update in range(2):
            opt.zero_grad();loss=0.;parts={}
            for profile in ('FP16','W8A8'):
                with precision_phase(model,'imagination'):
                    set_precision_profile(model,profile)
                    terms=[]
                    for name,l in layers:
                        y=l(samples[name]);target=targets[name];term=(y-target).square().mean()
                        # Synthetic ranking term on reward/event/contact modules only.
                        if recipe=='contact' and name.startswith(('reward_head','contact_head','event_head')):
                            term=term+.1*((y[1:]-y[:-1])-(target[1:]-target[:-1])).square().mean()
                        terms.append(term)
                    part=sum(terms);parts[profile]=float(part.detach());loss=loss+part
            loss.backward();gn=float(sum(p.grad.abs().sum() for p in model.parameters() if p.grad is not None));opt.step()
            model.qat_optimizer_steps.add_(1);model.optimizer_steps.add_(1)
            logs.append(dict(data_origin=ORIGIN,update=update+1,loss=float(loss.detach()),profiles=parts,gradient_l1=gn,objective='synthetic operator distillation'+(' plus synthetic output-difference ranking' if recipe=='contact' else '')))
        old=torch.load(V4/f'qat/{recipe}-checkpoint.pt',map_location='cpu',weights_only=False)
        old.update(state_dict=cpu_state(model),actual_qat_optimizer_updates=int(model.qat_optimizer_steps),profile_updates={p:int(old['profile_updates'][p])+2 for p in ('FP16','W8A8')},data_origin=ORIGIN,training_objective='synthetic operator distillation; no Task2 task windows')
        save(f'qat/{recipe}.pt',old);write(f'qat/{recipe}-training.json',logs)
        binding=dict(data_origin=ORIGIN,checkpoint_sha256=sha(D/f'qat/{recipe}.pt'),profiles_source_sha256=sha(D/'sources/profiles.py'),actual_updates=old['actual_qat_optimizer_updates'],profile_updates=old['profile_updates'],teacher=old['teacher_checkpoint_sha256'],training_complete=False)
        write(f'qat/{recipe}-binding.json',binding)
        check(recipe+'_QAT_nonzero_gradients',all(x['gradient_l1']>0 for x in logs))
        del model,policy,exe,opt;gc.collect();torch.cuda.empty_cache()
        # Real native loader, real CUDA integer GEMM; original kernels remain unchanged.
        model=restore(base,device='cuda');policy=SimpleNamespace(model=model,planner=SimpleNamespace(),_static_residual_cache={})
        exe,receipt=load_qat(policy,D/f'qat/{recipe}.pt',D/f'qat/{recipe}-binding.json')
        calls=[];native_int_mm=torch._int_mm
        def traced_int_mm(a,b):
            y=native_int_mm(a,b)
            calls.append(dict(a_shape=list(a.shape),b_shape=list(b.shape),a_dtype=str(a.dtype),b_dtype=str(b.dtype),out_dtype=str(y.dtype),device=str(a.device),operator='aten::_int_mm',a_sha256=tensor_sha(a),b_sha256=tensor_sha(b),out_sha256=tensor_sha(y)))
            return y
        torch._int_mm=traced_int_mm;rows=[];tensor_records={}
        try:
            with torch.no_grad(),precision_phase(model,'imagination'):
                for name,entry in exe.layers.items():
                    l=entry['layer'];x=samples[name]
                    with exe.profile('W8A8'):
                        ref=entry['fake_forward'](x);actual=l(x)
                    with exe.profile('FP16'):half=l(x)
                    diff=float((ref-actual).abs().max())
                    rows.append(dict(layer=name,input_shape=list(x.shape),max_abs_error_vs_fake_quant=diff,integer_output_sha256=tensor_sha(actual),FP16_output_sha256=tensor_sha(half),finite=bool(torch.isfinite(actual).all())))
                    tensor_records[name]=dict(input=x.cpu(),integer_output=actual.cpu(),fake_quant_output=ref.cpu(),FP16_output=half.cpu())
        finally:torch._int_mm=native_int_mm
        check(recipe+'_native_CUDA_INT8_all_layers',len(calls)==len(exe.layers) and all(x['device'].startswith('cuda') and x['a_dtype']=='torch.int8' and x['out_dtype']=='torch.int32' for x in calls),len(calls))
        check(recipe+'_integer_fake_agreement',max(x['max_abs_error_vs_fake_quant'] for x in rows)<1e-5,max(x['max_abs_error_vs_fake_quant'] for x in rows))
        write(f'qat/{recipe}-kernel-calls.json',calls);write(f'qat/{recipe}-layer-comparison.json',rows)
        save(f'qat/{recipe}-probe-tensors.pt',dict(data_origin=ORIGIN,checkpoint_sha256=binding['checkpoint_sha256'],records=tensor_records))
        qat_records.append(dict(recipe=recipe,checkpoint_sha256=binding['checkpoint_sha256'],native_loader='qat_export.load_qat',native_executor='qat_export.QATExecutor',integer_calls=len(calls),profile_updates=binding['profile_updates'],new_synthetic_QAT_updates=2,full_task_updates=0,source_sha256=sha(D/'sources/qat_export.py')))
        if recipe=='ordinary':del model,policy,exe;gc.collect();torch.cuda.empty_cache()
    write('QAT_EXECUTION_BINDINGS.json',qat_records)
    # Learn native utility network from actual bounded synthetic transition trials.
    run_allocator(model,exe,qat_records[-1]['checkpoint_sha256'],check)
    report['status']='PASS';report['checks_passed']=len(report['checks']);write('REPORT.json',report)
    print('COMPLETE',report['checks_passed'],flush=True)

@torch.no_grad()
def neural_probe(model,exe,state,goal,aperture,config,seed):
    """Native neural rollout subgraph plus explicitly synthetic transition evaluator."""
    from engine import action_to
    K,H=config['candidates'],config['horizon'];rng=np.random.default_rng(seed)
    base=action_to(state,np.asarray(goal),aperture)
    actions=np.clip(base+rng.normal(0,.12,(K,5)),-1,1);actions[:,3]=0;actions[0]=base
    a=torch.tensor(actions,dtype=torch.float32,device='cuda');h=torch.zeros(K,128,device='cuda');node=torch.zeros(K,64,device='cuda')
    # Numeric observed state conditions the hidden input; this is not an RGB encoder claim.
    h[:,:12]=torch.tensor(state,dtype=torch.float32,device='cuda')/150
    returns=torch.zeros(K,device='cuda');torch.cuda.synchronize();start=time.perf_counter()
    before=dict(exe.calls)
    with exe.profile(config['profile']),precision_phase(model,'imagination'):
        for step in range(H):
            h=model.imagination(torch.cat([h,node,a],-1),h)
            delta=a[:,:3]*20/150
            returns+=model.reward_head(torch.cat([h,node,delta],-1)).flatten()*(.99**step)
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    chosen=int(returns.argmax());nxt=transition(state,actions[chosen],False)
    utility=-float(np.linalg.norm(nxt[:3]-np.asarray(goal)))/150+.1*float(nxt[7])-.01*elapsed
    return dict(selected_candidate=chosen,action=actions[chosen].tolist(),next_state=nxt.tolist(),return_value=utility,
      neural_scores=returns.cpu().tolist(),elapsed_seconds=elapsed,executed_config=config,
      kernel_calls={p:exe.calls[p]-before[p] for p in before},H=H,K=K,probe_scope='native imagination/reward subgraph + v6 synthetic transition; not full QAWM/Isaac rollout')

def run_allocator(model,exe,qat_sha,check):
    db=open_database(V6);rows=list(db.execute("SELECT id,trace,plans FROM episodes WHERE study='ablation' AND method LIKE 'M0%' AND condition='task2_nominal' ORDER BY case_index LIMIT 64"));db.close()
    configs=[dict(id=f'{p}-H{h}-K{k}',profile=p,horizon=h,candidates=k,iterations=1) for p in ('FP16','W8A8') for h,k in ((3,8),(5,16),(10,16))]
    inputs=[];trials=[];cases=[]
    for i,(eid,tb,pb) in enumerate(rows):
        plans=unpack_plans(pb);p=plans[(i%3)*3+1];state=np.asarray(p['initial_state']);x=np.zeros(len(FEATURE_NAMES),np.float32)
        x[:9]=np.clip(np.tile([state[7],1-state[10],state[8]],3),.01,.99);x[9:]=[.3,1,1,np.linalg.norm(state[:3]-np.asarray(p['goal']))/150,1,0,10,1]
        inputs.append(x);cases.append((eid,state,p))
        for c in configs:
            trial=neural_probe(model,exe,state,p['goal'],p['aperture_goal'],c,7000+i)
            trial.update(case_id=eid,feature=x.tolist(),data_origin=ORIGIN,split='fit' if i<48 else 'validation');trials.append(trial)
    write('allocator/executed_trials.json',trials)
    torch.manual_seed(2026110703);net=UtilityRegressor()
    X=torch.tensor(np.array([r['feature'] for r in trials]),dtype=torch.float32)
    C=torch.stack([config_features(r['executed_config']) for r in trials]);Y=torch.tensor([r['return_value'] for r in trials])
    mask=torch.tensor([r['split']=='fit' for r in trials]);net.mean.copy_(X[mask].mean(0));net.scale.copy_(X[mask].std(0).clamp_min(.01));opt=torch.optim.AdamW(net.parameters(),lr=.003);logs=[]
    for step in range(300):
        opt.zero_grad();pred=net(X[mask],C[mask]);loss=(pred-Y[mask]).square().mean();loss.backward();opt.step()
        if (step+1)%10==0:logs.append(dict(update=step+1,fit_mse=float(loss.detach()),validation_mse=float((net(X[~mask],C[~mask])-Y[~mask]).square().mean().detach())))
    catalogue=[]
    for c in configs:
        timings=[r['elapsed_seconds'] for r in trials if r['executed_config']['id']==c['id']]
        catalogue.append(dict(c,measurements=len(timings),remaining_p95_seconds=float(np.quantile(timings,.95)),reserve_seconds=.001,peak_resident_bytes=int(torch.cuda.max_memory_allocated()),memory_reserve_bytes=0,measurement_scope='bounded neural probe only'))
    payload=dict(data_origin=ORIGIN,label_source='synthetic_transition_execution_return',qat_sha256=qat_sha,feature_names=list(FEATURE_NAMES),optimizer_updates=300,state_dict=cpu_state(net),catalogue=catalogue,fit_groups=[x[0] for x in cases[:48]],validation_groups=[x[0] for x in cases[48:]],architecture='native UtilityRegressor',physical_executor='v6 synthetic quasistatic kernel',native_task_evaluation=False)
    save('allocator/utility.pt',payload);write('allocator/training.json',logs)
    from synthetic_allocator_loader import SyntheticExecutionAllocator
    alloc=SyntheticExecutionAllocator(D/'allocator/utility.pt',qat_sha256=qat_sha)
    rejected=False
    try:LearnedAllocator(D/'allocator/utility.pt',qat_sha256=qat_sha)
    except ValueError:rejected=True
    check('production_loader_rejects_synthetic_labels',rejected)
    decisions=[]
    for i in range(48,64):
        eid,s,p=cases[i];x=torch.tensor(inputs[i]);chosen,scores=alloc.select(x,remaining_seconds=10,memory_bytes=2**30)
        actual=neural_probe(model,exe,s,p['goal'],p['aperture_goal'],chosen,7000+i)
        decisions.append(dict(case_id=eid,allocator_sha256=sha(D/'allocator/utility.pt'),qat_sha256=qat_sha,chosen=chosen,utility_scores=scores,execution=actual,data_origin=ORIGIN))
    write('allocator/decisions.json',decisions)
    check('allocator_disjoint_fit_validation',not set(payload['fit_groups'])&set(payload['validation_groups']))
    check('allocator_native_state_strict_load',all(torch.equal(v,alloc.model.state_dict()[k]) for k,v in net.state_dict().items()))
    check('allocator_selected_config_executed',all(r['chosen']['id']==r['execution']['executed_config']['id'] and r['execution']['kernel_calls'][r['chosen']['profile']]>0 for r in decisions),len(decisions))
    check('allocator_selection_is_network_argmax',all(r['chosen']['id']==max(r['utility_scores'],key=r['utility_scores'].get) for r in decisions))
    write('allocator/EXECUTION_BINDING.json',dict(allocator_sha256=sha(D/'allocator/utility.pt'),qat_sha256=qat_sha,native_regressor='learned_allocator.UtilityRegressor',native_selection='learned_allocator.LearnedAllocator.select',loader='synthetic_allocator_loader.SyntheticExecutionAllocator',source='explicit synthetic fixture adapter; production label guard unchanged',fit_cases=48,validation_cases=16,matched_trials=384,updates=300,decisions_executed=16,selection_counts={c['id']:sum(r['chosen']['id']==c['id'] for r in decisions) for c in configs}))
if __name__=='__main__':main()
