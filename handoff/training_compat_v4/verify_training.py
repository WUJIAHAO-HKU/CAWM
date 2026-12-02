"""Native QAWM training-format fixtures and deterministic resume tests, CPU only."""
from pathlib import Path
from types import SimpleNamespace
import argparse,copy,hashlib,json,random,sys,time,textwrap,ast
import torch
ROOT=Path(__file__).resolve().parent
R=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11')
E=R/'fixed10-matched-evaluation-v3-measurement-tolerance'
PLAN=E/'jobs/M0-frozen-current-v213-final_test-H10/plan.json'
VISUAL=('vision.','visibility_head.','orientation_head.','node_roi_project.','edge_roi_project.')
RECIPES=('ordinary','contact')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,obj):
    p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
def save(name,obj):
    p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True);torch.save(obj,p)
def equal(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b
def digest(obj):
    h=hashlib.sha256()
    def visit(v):
        if isinstance(v,torch.Tensor):
            h.update(str((str(v.dtype),list(v.shape))).encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(v,dict):
            for k in sorted(v,key=repr):visit(k);visit(v[k])
        elif isinstance(v,(list,tuple)):
            h.update(type(v).__name__.encode())
            for x in v:visit(x)
        else:h.update(repr(v).encode())
        h.update(b'\x00')
    visit(obj);return h.hexdigest()
def native_float_resume(model,opt,payload):
    source=(ROOT/'sources/train_full_joint.py').read_text()
    start=source.index("            resume=payload['resume']")
    end=source.index('        # Optimizer restoration',start)
    env=dict(model=model,optimizer=opt,payload=payload,rng=random.Random(),torch=torch,a=SimpleNamespace(device='cpu'),phase_key='H10')
    exec(compile(textwrap.dedent(source[start:end]),'native_float_resume_extract','exec'),env)
    return env
def native_qat_resume(models,opts,protocol):
    source=(ROOT/'sources/train_task_qat_reference.py').read_text()
    stable=next(ast.literal_eval(n.value) for n in ast.walk(ast.parse(source)) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='stable' for t in n.targets))
    start=source.index('   old=torch.load(a.resume')
    end=source.index('  if any(int(m.qat_optimizer_steps)',start)
    env=dict(a=SimpleNamespace(resume=str(ROOT/'qat/paired-resume.pt'),device='cpu'),torch=torch,stable=stable,protocol=protocol,recipes=RECIPES,models=models,optimizers=opts,rng=random.Random(),candidate_rng=torch.Generator())
    exec(compile(textwrap.dedent(source[start:end]),'native_qat_resume_extract','exec'),env)
    return env
def cloned_state(m):return {n:v.detach().cpu().clone() for n,v in m.state_dict().items()}
def grads(m):return {n:p.grad.detach().cpu().clone() for n,p in m.named_parameters() if p.grad is not None}
def restore_grads(m,gg):
    for n,p in m.named_parameters():p.grad=None if n not in gg else gg[n].to(p).clone()
def optimizer(m,qat=False):
    v=[p for n,p in m.named_parameters() if n.startswith(VISUAL)]
    o=[p for n,p in m.named_parameters() if not n.startswith(VISUAL)]
    groups=[dict(params=o,lr=1e-5),dict(params=v,lr=1e-6)] if qat else [dict(params=v,lr=1e-5,qawm_role='vision'),dict(params=o,lr=1e-4,qawm_role='other')]
    return torch.optim.AdamW(groups,weight_decay=1e-4)
def backward(m,scale=1.):
    # Synthetic differentiable fixture exercises every parameter and Adam moment.
    # It is intentionally separate from the physical-task training objective.
    loss=sum((p.square().mean()+p.mean()*torch.rand(())*.01) for p in m.parameters())
    (loss*scale).backward();return float(loss.detach())
def step(m,o,qat=False,scale=1.):
    evidence={};before={n:p.detach().clone() for n,p in m.named_parameters()}
    for p in m.parameters():
        if p.grad is not None:p.grad.div_(scale)
    for n,p in m.named_parameters():
        e=evidence.setdefault(n.split('.')[0],dict(tensors=0,nonzero_gradient_tensors=0,changed_tensors=0,gradient_abs_max=0.))
        e['tensors']+=1
        if p.grad is not None:
            value=float(p.grad.abs().max());e['gradient_abs_max']=max(e['gradient_abs_max'],value);e['nonzero_gradient_tensors']+=int(value>0)
    torch.nn.utils.clip_grad_norm_(m.parameters(),10.)
    o.step()
    for n,p in m.named_parameters():evidence[n.split('.')[0]]['changed_tensors']+=int(not torch.equal(before[n],p.detach()))
    o.zero_grad(set_to_none=True);m.optimizer_steps.add_(1)
    if qat:m.qat_optimizer_steps.add_(1)
    else:m.world_optimizer_steps.add_(1)
    return evidence
def fixture_stats(loss,weights):
    return dict(frame=3,H=10,image_support={},offsets=[0,4,9],motion_reference_views=0,motion_row_support=[False],terms={k:loss/sum(weights.values()) for k in weights},geometry_input='synthetic format fixture',future_input_boundary='synthetic format fixture',data_origin='synthetic',term_semantics='Numerical fixture loss distributed across native term keys for parser compatibility')
def component_record(r,profile,loss,weights):
    return dict(kind='task',profile=profile,recipe=r,loss=loss,motion_loss=0.,full_task=fixture_stats(loss,weights),teacher_consistency={},contact_support={},loss_coefficient=.5,shared_loss_scale=1024.,physics_valid_windows=0,physics_valid_controls=0,teacher_finger_near_offsets=0,actual_event_positive=[[0]*3 for _ in range(3)],actual_event_negative=[[0]*3 for _ in range(3)],actual_event_unknown=[[0]*3 for _ in range(3)],data_origin='synthetic')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--build',action='store_true');args=ap.parse_args()
    torch.set_num_threads(1);torch.manual_seed(20261106)
    plan=json.loads(PLAN.read_text())
    sys.path[:0]=[str(ROOT/'sources')]+[plan[k]['path'] for k in ('model_source','runtime','framework','package')]+[str(E/'learned-budget-v215')]
    from full_model import restore_full_model
    from training_recipe import apply_phase_hyperparameters
    from profiles import prepare_switchable,ProfileLinear,calibration_mode,set_precision_profile,scale_report
    from qat_export import load_qat
    original=torch.load(plan['checkpoint']['path'],map_location='cpu',weights_only=False)
    def restore(payload):
        return restore_full_model(payload,runtime_path=plan['runtime']['path'],runtime_sha256=plan['runtime']['sha256'],device='cpu',backend='tensor',allow_observer_migration=plan.get('allow_observer_migration') is True)
    def student(payload):
        m=restore(payload);prepare_switchable(m);return m
    report={'schema':'qawm-training-format-compatibility-v4','data_origin':'synthetic','device':'cpu','tests':{},'created_unix':time.time()}
    def check(name,condition,detail=None):
        report['tests'][name]={'passed':bool(condition),'detail':detail}
        print(name, 'PASS' if condition else 'FAIL',flush=True)
        if not condition:write('validation.json',report);raise AssertionError(name)
    check('native_float_trainer_source_hash',sha(ROOT/'sources/train_full_joint.py')==original['training_protocol']['full_source_files']['train_full_joint.py'])
    check('native_phase_recipe_source_hash',sha(ROOT/'sources/training_recipe.py')==original['training_protocol']['full_source_files']['training_recipe.py'])
    expected={}
    if args.build:
        m=restore(original)
        with torch.no_grad():
            for p in m.parameters():p.normal_(0,.015)
            for n in ('optimizer_steps','world_optimizer_steps','perception_optimizer_steps'):getattr(m,n).zero_()
        o=optimizer(m);rng=random.Random(20261106);logs=[]
        for i in range(2):
            loss=backward(m);ev=step(m,o)
            logs.append(dict(data_origin='synthetic',objective='full-parameter numerical fixture',attempt=i+1,epoch=0,episode_id=['synthetic-format-000'],sample_indices=[i],frame_or_start=[i],physical_microbatch=1,phase_key='H10',phase_updates=i,effective_batch_pending=0,geometry_weight=1.,phase_learning_rates=[dict(role=g['qawm_role'],lr=g['lr']) for g in o.param_groups],stats=fixture_stats(loss,original['training_protocol']['loss_weights']),optimizer_committed=True,phase_updates_after=i+1,evidence=ev,total_optimizer_steps=i+1,world_optimizer_steps=i+1,perception_optimizer_steps=0,elapsed_s=0.,motion_gradient_attribution='full-parameter synthetic numerical objective'))
        pending_loss=backward(m,.5)
        protocol=copy.deepcopy(original['training_protocol']);protocol.update(data_origin='synthetic',formal=False,seed=20261106,current_stage='Native format/resume fixture',initialization='Fresh deterministic synthetic parameters',initial_weights_only_transfer=None,raw_sample_count=3)
        for key in ('dataset_manifest_sha256','weak_image_label_manifest_sha256','quality_sha256','event_manifest_sha256','reward_sidecar_manifest_sha256'):
            protocol[key]=hashlib.sha256(('synthetic-fixture:'+key).encode()).hexdigest()
        protocol['model_source']=plan['model_source']['path'];protocol['runtime']=plan['runtime']['path']
        payload=dict(config=original['config'],architecture=original['architecture'],architecture_config=original['architecture_config'],state_dict=cloned_state(m),training_protocol=protocol,physical_provenance=m.integrated_physics_provenance,data_origin='synthetic',resume=dict(phase_updates={'grounding':0,'H1':0,'H5':0,'H10':2},phase_key='H10',optimizer=o.state_dict(),sampler_rng=rng.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=None,order=[2,0,1],cursor=1,epoch=0,attempts=3,pending=1,pending_rows=[{'sample_indices':[2],'data_origin':'synthetic'}],pending_gradients=grads(m)))
        save('float/checkpoint.pt',payload);write('float/protocol.json',protocol)
        pending_row={k:v for k,v in logs[-1].items() if k not in ('optimizer_committed','phase_updates_after','evidence','total_optimizer_steps','world_optimizer_steps','perception_optimizer_steps','elapsed_s','motion_gradient_attribution')}
        pending_row.update(attempt=3,phase_updates=2,accumulated_not_optimizer_update=True,effective_batch_pending=0,stats=fixture_stats(pending_loss,protocol['loss_weights']))
        logs.append(pending_row)
        payload['resume']['pending_rows']=[pending_row];save('float/checkpoint.pt',payload)
        (ROOT/'float/training.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in logs))
        write('float/status.json',dict(data_origin='synthetic',phase='bounded_incomplete',complete=False,phase_updates=payload['resume']['phase_updates'],pending_effective_batch_samples=1,rejected_samples=0,actual_optimizer_updates_this_block=2,actual_motion_updates_this_block=2,checkpoint_sha256=sha(ROOT/'float/checkpoint.pt'),control_qualified=False,orientation_qualified=False,stop_reason='fixture_boundary'))
        # Continue the live, never-reloaded trainer after the checkpoint write.
        backward(m,.5);step(m,o)
        expected['float']={'model':digest(m.state_dict()),'optimizer':digest(o.state_dict())}
        write('continuous_expected.json',expected)
    payload=torch.load(ROOT/'float/checkpoint.pt',map_location='cpu',weights_only=True)
    check('float_native_resume_keys',set(payload['resume'])==set(original['resume']))
    a=restore(payload);b=restore(payload)
    check('float_strict_model_load',equal(a.state_dict(),payload['state_dict']))
    oa=optimizer(a);ob=optimizer(b)
    for m,o in ((a,oa),(b,ob)):
        env=native_float_resume(m,o,copy.deepcopy(payload))
        apply_phase_hyperparameters(o,payload['training_protocol']['training_recipe'],'H10',optimizer_was_restored=True)
    check('float_native_sampler_cursor_counters',env['pending']==1 and env['cursor']==1 and env['counts']==payload['resume']['phase_updates'] and env['rng'].getstate()==payload['resume']['sampler_rng'])
    check('float_adam_moments_loaded',equal(oa.state_dict(),payload['resume']['optimizer']))
    check('float_pending_gradients_loaded',equal(grads(a),payload['resume']['pending_gradients']))
    def next_float(m,o):
        randomizer=random.Random();randomizer.setstate(payload['resume']['sampler_rng'])
        torch.set_rng_state(payload['resume']['torch_rng']);draw=randomizer.randrange(100000)
        backward(m,.5);step(m,o);return draw
    da=next_float(a,oa);db=next_float(b,ob)
    check('float_next_update_exact',da==db and equal(a.state_dict(),b.state_dict()) and equal(oa.state_dict(),ob.state_dict()))
    expected=json.loads((ROOT/'continuous_expected.json').read_text())
    check('float_uninterrupted_vs_resume_exact',digest(a.state_dict())==expected['float']['model'] and digest(oa.state_dict())==expected['float']['optimizer'])
    before=copy.deepcopy(ob.state_dict()['state']);application=apply_phase_hyperparameters(ob,payload['training_protocol']['training_recipe'],'grounding',optimizer_was_restored=True)
    check('phase_lr_switch_preserves_adam',equal(before,ob.state_dict()['state']) and ob.param_groups[0]['lr']==payload['training_protocol']['training_recipe']['grounding']['vision_learning_rate'],application)
    if args.build:
        models={r:student(payload) for r in RECIPES}
        for m in models.values():
            calibration_mode(m,True);set_precision_profile(m,'W8A8');m._precision_state.phase='imagination'
            with torch.no_grad():
                for layer in m.modules():
                    if isinstance(layer,ProfileLinear):layer(torch.randn(8,layer.in_features))
            calibration_mode(m,False);m._precision_state.phase='observation'
        # Same initialization/observers for paired recipes.
        models['contact'].load_state_dict(models['ordinary'].state_dict(),strict=True)
        opts={r:optimizer(m,True) for r,m in models.items()}
        qat_losses={};qat_evidence={}
        for r,m in models.items():
            for i in range(2):
                qat_losses[r,i]=backward(m,1024.);qat_evidence[r,i]=step(m,opts[r],True,1024.)
            if r=='ordinary':backward(m,512.)
        profiles={r:{'FP16':2,'W8A8':2} for r in RECIPES}
        rank={r:dict(optimizer_updates_with_rank_pairs=0,trained_pairs_seen=0,optimizer_updates_with_nonzero_rank_gradient=0) for r in RECIPES}
        mechanism={r:dict(physics_valid_windows=0,physics_valid_controls=0,finger_near_offsets=0,event_positive=[[0]*3 for _ in range(3)],event_negative=[[0]*3 for _ in range(3)],event_unknown=[[0]*3 for _ in range(3)]) for r in RECIPES}
        candidate_rng=torch.Generator().manual_seed(73);candidates=torch.randn(1,16,10,5,generator=candidate_rng)*.01
        template=torch.load(E/'learned-budget-v215/contact178.pt',map_location='cpu',weights_only=True)
        qp=copy.deepcopy(template['qat_training_protocol'])
        qp.update(data_origin='synthetic',formal=False,recipes=list(RECIPES),objective='full-parameter numeric fixture',physical_task_microbatch=1,effective_batch=1,teacher_checkpoint_sha256=sha(ROOT/'float/checkpoint.pt'),initialization_sha256=hashlib.sha256(b'synthetic-common-initialization').hexdigest(),quantized_operators=models['contact']._qat_metadata['quantized_operators'],seed=20261106)
        qp['fixture_source_reference']=dict(reviewed_trainer_sha256=sha(ROOT/'sources/train_task_qat_reference.py'),export_recorded_trainer_sha256=template['qat_training_protocol']['qat_source_files']['train_task_qat.py'])
        for key in ('dataset_manifest_sha256','weak_image_label_manifest_sha256','quality_sha256','event_manifest_sha256','reward_sidecar_manifest_sha256'):qp[key]=payload['training_protocol'][key]
        qp['campaign_contract_hashes']={};qp['teacher_float_counts']={'float_world_optimizer_steps':2,'float_perception_optimizer_steps':0,'total_optimizer_steps':2}
        ledger=[dict(update=i,H=10,samples=[dict(episode_id='synthetic-format-000',start=i)],candidate_actions_sha256=hashlib.sha256(candidates.numpy().tobytes()).hexdigest()) for i in (1,2)]
        component_plan=[]
        for r in RECIPES:
            for profile in ('FP16','W8A8'):
                component_plan.append(dict(kind='task',recipe=r,profile=profile,start=0,end=1))
                if r=='contact':component_plan.append(dict(kind='ranking',recipe=r,profile=profile,start=0,end=1))
        pending=dict(H=10,selected=[(0,3)],candidates=candidates,cursor=1,components=component_plan,records=[component_record('ordinary','FP16',qat_losses['ordinary',1],qp['task_loss_weights'])],attempt=3,samples=[dict(episode_id='synthetic-format-000',start=3)],candidate_actions_sha256=ledger[0]['candidate_actions_sha256'])
        resume=dict(actual=2,attempts=3,pending=pending,orders={1:[0],5:[0],10:[0]},cursors={1:0,5:0,10:1},epochs={1:0,5:0,10:0},committed=ledger,profile_counts=profiles,rank_support=rank,mechanism_counts=mechanism,loss_scale=1024.,loss_scale_backoffs=0,sampler_rng=random.Random(1009).getstate(),candidate_rng=candidate_rng.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=None)
        save('qat/paired-resume.pt',dict(data_origin='synthetic',qat_training_protocol=qp,models={r:cloned_state(m) for r,m in models.items()},optimizers={r:o.state_dict() for r,o in opts.items()},pending_gradients={r:grads(m) for r,m in models.items()},resume=resume))
        write('qat/protocol.json',qp)
        for r,m in models.items():
            export=dict(data_origin='synthetic',architecture=payload['architecture'],quantization_architecture='full-task-switchable-master-v1',config=payload['config'],state_dict=cloned_state(m),training_protocol=payload['training_protocol'],qat_training_protocol=qp,quantization_metadata=m._qat_metadata,actual_qat_optimizer_updates=2,profile_updates=profiles[r],ranking_support=rank[r],mechanism_counts=mechanism[r],shared_loss_scale=1024.,loss_scale_backoffs=0,common_committed_sample_ledger=ledger,initialization_sha256=qp['initialization_sha256'],teacher_checkpoint_sha256=qp['teacher_checkpoint_sha256'],scale_report=scale_report(m))
            save('qat/'+r+'-checkpoint.pt',export)
            write('qat/'+r+'-binding.json',dict(data_origin='synthetic',checkpoint_sha256=sha(ROOT/'qat'/f'{r}-checkpoint.pt'),profiles_source_sha256=sha(E/'learned-budget-v215/profiles.py'),actual_updates=2,profile_updates=profiles[r],teacher=qp['teacher_checkpoint_sha256'],training_complete=False))
        rows=[dict(data_origin='synthetic',objective='full-parameter numeric fixture',attempt=i,actual_paired_optimizer_updates=i,H=10,samples=ledger[i-1]['samples'],candidate_actions_sha256=ledger[i-1]['candidate_actions_sha256'],candidate_actions=candidates.tolist(),components=[component_record(r,p,qat_losses[r,i-1],qp['task_loss_weights']) for r in RECIPES for p in ('FP16','W8A8')],evidence={r:qat_evidence[r,i-1] for r in RECIPES},matched_data_and_candidate_order=True,elapsed_s=0.) for i in (1,2)]
        (ROOT/'qat/training.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
        write('qat/status.json',dict(data_origin='synthetic',phase='bounded_incomplete',complete=False,actual_qat_optimizer_updates={r:2 for r in RECIPES},profile_updates=profiles,rank_support=rank,pending_component_cursor=1,checkpoint_sha256=sha(ROOT/'qat/paired-resume.pt')))
        for r,m in models.items():
            torch.set_rng_state(resume['torch_rng']);backward(m,512. if r=='ordinary' else 1024.);step(m,opts[r],True,1024.)
            expected[r]={'model':digest(m.state_dict()),'optimizer':digest(opts[r].state_dict())}
        write('continuous_expected.json',expected)
    paired=torch.load(ROOT/'qat/paired-resume.pt',map_location='cpu',weights_only=True)
    # Run the project's original curve extraction statements on fixture logs.
    export_source=(ROOT/'sources/export_training_curves_v198.py').read_text()
    export_code=next(ast.literal_eval(n.value) for n in ast.parse(export_source).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CODE' for t in n.targets))
    tree=ast.parse(export_code)
    float_loop=next(n for n in ast.walk(tree) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='row' and any(isinstance(x,ast.If) and 'optimizer_committed' in ast.unparse(x.test) for x in n.body))
    records=[json.loads(s) for s in (ROOT/'float/training.jsonl').read_text().splitlines()]
    extracted=[];env=dict(rows=records,protocol=payload['training_protocol'],out=extracted,variant='M0',h=10,origin='synthetic-fixture')
    exec(compile(ast.Module(body=[float_loop],type_ignores=[]),'native_curve_float','exec'),env)
    check('native_float_curve_parser',len(extracted)==2 and [r['phase_update'] for r in extracted]==[1,2] and all(abs(r['weighted_total']-sum(records[i]['stats']['terms'][k]*payload['training_protocol']['loss_weights'][k] for k in payload['training_protocol']['loss_weights']))<1e-10 for i,r in enumerate(extracted)))
    qat_function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='qat')
    qat_records=[json.loads(s) for s in (ROOT/'qat/training.jsonl').read_text().splitlines()]
    env={'log':lambda p,label:(qat_records,paired['qat_training_protocol'])}
    exec(compile(ast.Module(body=[qat_function],type_ignores=[]),'native_curve_qat','exec'),env)
    qout=[];env['qat'](ROOT/'qat/training.jsonl','synthetic-fixture',qout)
    check('native_qat_curve_parser',len(qout)==2 and all(len(r['parts'])==4 for r in qout))
    write('parsed_curves.json',dict(data_origin='synthetic',float=extracted,qat=qout))
    loaded_models={r:student(payload) for r in RECIPES};loaded_opts={r:optimizer(m,True) for r,m in loaded_models.items()}
    env=native_qat_resume(loaded_models,loaded_opts,paired['qat_training_protocol'])
    check('qat_native_paired_resume_block',env['actual']==2 and equal(env['pending'],paired['resume']['pending']) and env['rng'].getstate()==paired['resume']['sampler_rng'] and torch.equal(env['candidate_rng'].get_state(),paired['resume']['candidate_rng']) and torch.equal(torch.get_rng_state(),paired['resume']['torch_rng']))
    expected=json.loads((ROOT/'continuous_expected.json').read_text())
    for r in RECIPES:
        a=student(payload);b=student(payload);oa=optimizer(a,True);ob=optimizer(b,True)
        for m,o in ((a,oa),(b,ob)):
            m.load_state_dict(paired['models'][r],strict=True);o.load_state_dict(copy.deepcopy(paired['optimizers'][r]));restore_grads(m,paired['pending_gradients'][r])
        check(r+'_qat_strict_load',equal(a.state_dict(),paired['models'][r]) and equal(oa.state_dict(),paired['optimizers'][r]) and equal(grads(a),paired['pending_gradients'][r]) and int(a.qat_optimizer_steps)==paired['resume']['actual'])
        for m,o in ((a,oa),(b,ob)):
            torch.set_rng_state(paired['resume']['torch_rng']);backward(m,512. if r=='ordinary' else 1024.);step(m,o,True,1024.)
        check(r+'_qat_next_update_exact',equal(a.state_dict(),b.state_dict()) and equal(oa.state_dict(),ob.state_dict()))
        check(r+'_uninterrupted_vs_resume_exact',digest(a.state_dict())==expected[r]['model'] and digest(oa.state_dict())==expected[r]['optimizer'])
        check(r+'_native_resume_matches',equal(loaded_models[r].state_dict(),paired['models'][r]) and equal(loaded_opts[r].state_dict(),paired['optimizers'][r]) and equal(grads(loaded_models[r]),paired['pending_gradients'][r]))
        policy=SimpleNamespace(model=restore(payload),planner=SimpleNamespace(),_static_residual_cache={})
        executor,receipt=load_qat(policy,ROOT/'qat'/f'{r}-checkpoint.pt',ROOT/'qat'/f'{r}-binding.json')
        check(r+'_native_qat_export_loader',receipt['actual_updates']==2 and len(executor.layers)==len(paired['qat_training_protocol']['quantized_operators']),{'operators':len(executor.layers)})
        executor.integer_enabled=False;policy.model._precision_state.phase='imagination'
        for profile in ('FP16','W8A8'):
            executor.select(policy.model,profile)
            with torch.no_grad():
                valid=all(bool(row['layer'](torch.randn(2,row['layer'].in_features)).isfinite().all()) for row in executor.layers.values())
            check(r+'_'+profile+'_all_operators_finite',valid,{'backend':'CPU FP16' if profile=='FP16' else 'CPU fake quant; CUDA integer kernel not exercised'})
    report['passed']=all(x['passed'] for x in report['tests'].values());report['parameter_count']=sum(p.numel() for p in a.parameters())
    report['native_loader_sources']={n:dict(path=str(sys.modules[n].__file__),sha256=sha(sys.modules[n].__file__)) for n in ('full_model','profiles','qat_export','training_recipe')}
    report['scope']={'native_model_restore':True,'native_qat_export_loader':True,'native_curve_parser':True,'optimizer_resume_operations':'Executed extracted native resume blocks; float trainer hash matches original checkpoint; QAT block from versioned source snapshot','full_training_cli':False,'physical_task_loss':False,'cuda_rng_branch':False,'integer_cuda_execution':False,'scheduler':'No standalone scheduler; native phase LR application tested'}
    write('validation.json',report)
    write('contract.json',dict(data_origin='synthetic',version=4,float_resume_keys=sorted(payload['resume']),qat_resume_keys=sorted(paired['resume']),float_parameter_groups=['vision','other'],qat_parameter_groups=['other','vision'],native_sources={str(p):sha(p) for p in (ROOT/'sources').glob('*.py')},runtime_bindings={k:plan[k] for k in ('model_source','runtime','framework','package')},abi={'float_model_state':{n:{'shape':list(v.shape),'dtype':str(v.dtype)} for n,v in payload['state_dict'].items()},'qat_model_state':{n:{'shape':list(v.shape),'dtype':str(v.dtype)} for n,v in paired['models']['contact'].items()}},report='validation.json'))
    write('files.json',{str(p.relative_to(ROOT)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.name not in ('files.json','inspection.txt')})
    print(json.dumps({'passed':report['passed'],'tests':len(report['tests']),'parameters':report['parameter_count']}),flush=True)
if __name__=='__main__':main()
