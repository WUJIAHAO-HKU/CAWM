"""Adopt an actually qualified adjoint without interrupting training workers.

Only idle scheduling owners are replaced. Existing full training blocks keep
their GPU leases and finish naturally. The replacement owners recognize those
workers and resume the same checkpoint, sampler, optimizer and update budget.
"""
from pathlib import Path
import hashlib,json,os,shutil,signal,subprocess,time,traceback
B=Path('/opt/qawm-contact');T=B/'round11/matched-contact-campaign-v5-visual-reference'
QA=B/'round11/selected-normal-adjoint-full-B4-v1'
OLD=B/'round11/canonical-runtime-v18-stable-RGB-contact-likelihood'
NEW=B/'round11/canonical-runtime-v19-selected-normal-adjoint'
PY=str(B/'envs/train/bin/python');ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p=Path(p);tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(v,indent=2));tmp.replace(p)
def argv(pid):
    try:return [v.decode() for v in Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0') if v]
    except (FileNotFoundError,ProcessLookupError):return []
def find(script,role=None):
    hits=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        a=argv(int(p.parent.name))
        if str(script) in a and (role is None or a[-1:]==[role]):hits.append((int(p.parent.name),a))
    if len(hits)!=1:raise RuntimeError('Need exactly one owned scheduler:'+str(script)+':'+str(hits))
    return hits[0]

state=dict(phase='preflight',pid=os.getpid(),training_workers_interrupted=False,formal_updates_added_by_activation=0)
save(ROOT/'ACTIVATION.json',state)
admission=read(QA/'FULL_B4_ADMISSION.json')
assert admission['phase']=='qualified_for_adoption_review'
assert admission['all18_groups_accepted'] and admission['loss_forward_bitwise_equal']
assert admission['isolated_post_step_parameters_close'] and admission['selected_adjoint_backward_exercised']
for key,rel in [('reference_status_sha256','reference/status.json'),('candidate_status_sha256','candidate/status.json'),
 ('reference_evidence_sha256','reference/numerical-evidence.pt'),('candidate_evidence_sha256','candidate/numerical-evidence.pt')]:
    assert sha(QA/rel)==admission[key],key
assert sha(QA/'selected_normal_adjoint_candidate.py')==admission['source_sha256']
owner=read(QA/'OWNER.json')
assert owner.get('scheduler_resumed') is True
assert not any('selected_adjoint_B4_validation_owner.py' in a for a in argv(owner['pid']))
qat_status=read(T/'operations/QAT-owner-status.json')
assert qat_status['phase']=='awaiting_matched_full_M0','Do not replace active formal QAT'
import torch
teacher=torch.load(T/'runs/M0/seed0/H10/checkpoint.pt',map_location='cpu',weights_only=True)
assert teacher['resume']['phase_updates']['H10']<100
del teacher
reference_timing=admission['reference_training_call_timing']
candidate_timing=admission['candidate_training_call_timing']
reference_cost=reference_timing['forward_s']+reference_timing['backward_s']
candidate_cost=candidate_timing['forward_s']+candidate_timing['backward_s']
if candidate_cost>=reference_cost:
    state.update(phase='not_adopted_GPU_training_speedup_not_established',numerical_qualification_passed=True,
        reference_training_call_timing=reference_timing,candidate_training_call_timing=candidate_timing,
        existing_training_owners_not_replaced=True)
    save(ROOT/'ACTIVATION.json',state)
    raise SystemExit(0)
queue=B/'round11/remaining-ablations-shared-pretraining-v1'
assert not any((T/'runs'/role/'seed0/H1/checkpoint.pt').exists() for role in ['A1','A3'])
old_owners={role:find(T/'matched_experiment_owner_v13_exact_graph.py',role) for role in ['M0','A2']}
old_owners['QAT']=find(T/'qat_owner_v6_expanded_H10.py','QAT')
old_owners['A1A3']=find(queue/'queue-source/remaining_ablation_owner.py')
new_started=[];stopped=[]
try:
    if NEW.exists():raise RuntimeError('Preserve existing backend release')
    shutil.copytree(OLD,NEW,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(QA/'selected_normal_adjoint_candidate.py',NEW/'selected_normal_adjoint_candidate.py')
    # These are qualification receipts for this new execution implementation.
    shutil.copy2(QA/'FULL_B4_ADMISSION.json',NEW/'SELECTED_ADJOINT_FULL_B4_PROOF.json')
    source=(NEW/'run_canonical_backend.py').read_text()
    anchor='    normal_graph_handles.append(install_normal_graph(model,event=normal_graph_event))'
    assert source.count(anchor)==1
    source=source.replace(anchor,anchor+'\n    from selected_normal_adjoint_candidate import install as install_selected_adjoint\n    selected_adjoint_handles.append(install_selected_adjoint(model))',1)
    source=source.replace('RGB_loss_handles=[]','RGB_loss_handles=[];selected_adjoint_handles=[]',1)
    anchor='    return original_save(payload,*a,**kw)'
    assert source.count(anchor)==1
    source=source.replace(anchor,"    if isinstance(payload,dict) and 'state_dict' in payload and 'training_protocol' in payload:\n"
        "        payload=dict(payload,selected_normal_adjoint_provenance=dict(full_original_forward_search=True,\n"
        "            original_constraints_and_boundary_selection_retained=True,first_order_equivalent_selected_branch_backward=True,\n"
        "            full_B4_H10_admission_sha256=hashlib.sha256((release/'SELECTED_ADJOINT_FULL_B4_PROOF.json').read_bytes()).hexdigest(),\n"
        "            actual_execution=[h.snapshot() for h in selected_adjoint_handles],formal_admission='qualified_for_training_continuation'))\n"+anchor,1)
    compile(source,str(NEW/'run_canonical_backend.py'),'exec');(NEW/'run_canonical_backend.py').write_text(source)
    manifest=read(OLD/'source-manifest.json')
    for name in ['run_canonical_backend.py','selected_normal_adjoint_candidate.py','SELECTED_ADJOINT_FULL_B4_PROOF.json']:
        manifest['files'][name]=sha(NEW/name)
    save(NEW/'source-manifest.json',manifest)
    save(NEW/'ADMISSION.json',dict(phase='prepared_pending_CLI_smoke',backend_manifest_sha256=sha(NEW/'source-manifest.json')))
    smoke=[PY,str(NEW/'run_canonical_backend.py'),str(QA/'full_B4_validation.py'),
        '--model-source',str(T/'source'),'--runtime',str(B/'round11/integrated-release-v7-margin2'),
        '--output',str(ROOT/'launcher-only'),'--projection-variant','reference','--check-entry']
    result=subprocess.run(smoke,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2'),
        stdout=(ROOT/'CLI-smoke.log').open('ab'),stderr=subprocess.STDOUT,timeout=90)
    if result.returncode:raise RuntimeError('New backend CLI failed; no owner replaced')
    save(NEW/'ADMISSION.json',dict(phase='qualified_for_training_continuation',
        backend_manifest_sha256=sha(NEW/'source-manifest.json'),parent_backend_manifest_sha256=sha(OLD/'source-manifest.json'),
        selected_normal_adjoint_source_sha256=admission['source_sha256'],
        full_B4_H10_numerical_admission=dict(path=str(QA/'FULL_B4_ADMISSION.json'),sha256=sha(QA/'FULL_B4_ADMISSION.json')),
        NN_architecture_training_data_recipe_or_budgets_changed=False,
        H1_H5_backend_unchanged=True,forward_original_exhaustive_search_retained=True,optimizer_state_not_reset=True))
    # Replace H10's numerical executor in versioned scheduling sources. H1/H5
    # keep v17. Existing worker detection includes the true H10 entry path.
    source=(T/'matched_experiment_owner_v13_exact_graph.py').read_text().replace(OLD.name,NEW.name)
    old="                    if str(ROOT/'source/train_full_joint.py').encode() not in values or str(out).encode() not in values:break"
    new="                    if not any(v.endswith(b'/train_full_joint.py') for v in values) or str(out).encode() not in values:break"
    assert source.count(old)==1;source=source.replace(old,new)
    main_owner=T/'matched_experiment_owner_v14_selected_adjoint.py';compile(source,str(main_owner),'exec');main_owner.write_text(source)
    source=(T/'qat_owner_v6_expanded_H10.py').read_text().replace(OLD.name,NEW.name)
    qat_owner=T/'qat_owner_v7_selected_adjoint.py';compile(source,str(qat_owner),'exec');qat_owner.write_text(source)
    src=queue/'queue-source';dst=queue/'queue-source-v19';dst.mkdir(exist_ok=False)
    shutil.copy2(src/'bind_remaining_ablation_H10_parent.py',dst/'bind_remaining_ablation_H10_parent.py')
    source=(src/'remaining_ablation_owner.py').read_text().replace(OLD.name,NEW.name)
    ablation_owner=dst/'remaining_ablation_owner.py';compile(source,str(ablation_owner),'exec');ablation_owner.write_text(source)
    manifest=read(src/'REMAINING_ABLATION_QUEUE_MANIFEST.json')
    for key,path in [('queue_source',ablation_owner),('H10_binder',dst/'bind_remaining_ablation_H10_parent.py'),('backend19',NEW/'source-manifest.json')]:
        manifest['inputs'][key]=dict(path=str(path),sha256=sha(path))
    manifest['numerical_adjoint_amendment']=dict(only_H10_executor_changed=True,old_inputs_retained=True,admission_sha256=sha(NEW/'ADMISSION.json'))
    save(dst/'REMAINING_ABLATION_QUEUE_MANIFEST.json',manifest)
    state.update(phase='versioned_sources_prepared',old_owned_schedulers={k:dict(pid=p,command=a) for k,(p,a) in old_owners.items()},
        backend_manifest_sha256=sha(NEW/'source-manifest.json'),epoch=time.time())
    save(ROOT/'ACTIVATION.json',state)
    for role,(pid,expected) in old_owners.items():
        if argv(pid)!=expected:raise RuntimeError('Owned scheduler identity changed:'+role)
        os.kill(pid,signal.SIGTERM);stopped.append(role)
    deadline=time.time()+15
    while any(argv(p)==a for p,a in old_owners.values()) and time.time()<deadline:time.sleep(.2)
    if any(argv(p)==a for p,a in old_owners.values()):raise RuntimeError('Owned scheduler teardown pending')
    for role,source,extra in [('M0',main_owner,['M0']),('A2',main_owner,['A2']),('QAT',qat_owner,['QAT']),('A1A3',ablation_owner,[])]:
        child=subprocess.Popen([PY,'-u',str(source),*extra],env=dict(os.environ,OMP_NUM_THREADS='2'),
            stdout=(ROOT/(role+'-new-owner.log')).open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
        new_started.append((role,child));time.sleep(.7)
        if child.poll() is not None:raise RuntimeError('New scheduler exited:'+role)
    state.update(phase='qualified_adjoint_owners_active',new_owners={r:dict(pid=p.pid) for r,p in new_started},
        old_training_workers_signalled=False,epoch=time.time())
    save(ROOT/'ACTIVATION.json',state)
except BaseException as error:
    state.update(phase='activation_failed',error=repr(error),traceback=traceback.format_exc(),epoch=time.time())
    # Startup failure restores owned schedulers; existing scientific workers
    # were never signalled and retain their own GPU leases/checkpoints.
    for _,p in new_started:
        if p.poll() is None:p.terminate();p.wait(timeout=10)
    restored={}
    for role in stopped:
        _,command=old_owners[role]
        child=subprocess.Popen(command,env=dict(os.environ,OMP_NUM_THREADS='2'),
            stdout=(ROOT/(role+'-rollback-owner.log')).open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
        restored[role]=child.pid
    state['restored_owned_schedulers']=restored;save(ROOT/'ACTIVATION.json',state);raise
