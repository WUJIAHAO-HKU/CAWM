"""Adopt only an owned supervisor; never interrupt its running GPU transaction."""
from pathlib import Path
import hashlib,json,os,signal,time

D=Path(__file__).resolve().parent
B=Path('/opt/qawm-contact')
Q=B/'round11/fixed10-grasp-repaired-v2/QAT-fixed10-v44'
P=B/'round11/full-training-gradient-qualification-v104'


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def binding(p):
    return dict(path=str(p),sha256=sha(p))


def write(name,value):
    value=dict(value,pid=os.getpid(),epoch=time.time())
    p=D/(name+'.pending')
    p.write_text(json.dumps(value,indent=2)+'\n')
    p.replace(D/(name+'.json'))


def process(pid):
    p=Path('/proc')/str(pid)
    try:
        fields=(p/'stat').read_text().rsplit(')',1)[1].split()
        return dict(cmdline=(p/'cmdline').read_bytes(),state=fields[0],start_ticks=fields[19])
    except FileNotFoundError:
        return None


def prepare():
    until=time.time()+7*86400
    while time.time()<until:
        status=read(P/'STATUS.json')
        if status['phase']=='requires_repair':
            raise RuntimeError('Full neural-gradient proof failed; original QAT owner remains unchanged')
        if status['phase']=='complete_full_neural_gradient_proof':
            break
        write('HANDOFF_STATUS',dict(phase='waiting_actual_complete_gradient_proof',proof_phase=status['phase'],
            compared_cases=len(status.get('rows',[])),original_live_QAT_unchanged=True))
        time.sleep(20)
    else:
        raise TimeoutError('Full neural-gradient proof deadline exceeded')
    if not status.get('NN_weights_unchanged') or len(status['rows'])!=18:
        raise RuntimeError('Incomplete whole-model proof')
    scale=None
    # Every physical VJP must be exact. Full neural comparisons retain the
    # original canonical numerical criterion; only convolution reductions may
    # differ at the observed floating-point level.
    for row in status['rows']:
        if not all(row[k] for k in ['full_loss_identical','validity_identical','all_neural_gradient_comparisons_passed']):
            raise RuntimeError('Incomplete task/ranking equivalence')
        backend=row['fused_backend']
        if backend['reference_fallback_calls'] or not backend['checks']:
            raise RuntimeError('Proof did not execute the fused physical backend')
        if not all(c.get('accepted') and all(v==0 for v in c.get('VJP_error_by_input',[])) for c in backend['checks'].values()):
            raise RuntimeError('Physical VJP differs from the original core')
        for check in row['neural_gradient_checks']:
            if not check['bitwise_equal'] and not check['name'].startswith('vision.features.'):
                raise RuntimeError('A non-convolution neural gradient differs')
        current_scale=row['original_record']['shared_loss_scale']
        scale=current_scale if scale is None else scale
        if current_scale!=scale or any((c['max_absolute_difference'] or 0)/scale>1e-6 for c in row['neural_gradient_checks']):
            raise RuntimeError('Convolution gradient roundoff exceeds numerical admission')
    sources=[D/n for n in ['fused_training_executor_v101.py','fused_tiny_qp_candidate_v76.py',
        'qualified_qat_entry_v108.py','launch_qualified_qat_v108.py','await_qualified_training_handoff_v108.py']]
    sources.extend([P/'qualify_full_training_gradients_v104.py',P/'fused_training_executor_v101.py',
                    P/'fused_tiny_qp_candidate_v76.py'])
    admission=dict(schema='qawm-complete-physics-VJP-and-neural-gradient-admission-v108',
        full_neural_gradient_proof=binding(P/'STATUS.json'),
        micro_recurrent_eager_oracle_proof=binding(B/'round11/fused-training-vjp-v99/STATUS.json'),
        immutable_files=[binding(p) for p in sources],
        physical_VJPs_and_non_convolution_neural_gradients_bitwise_equal=True,
        allowed_neural_roundoff='CNN reduction only, original canonical criterion and unscaled max difference<=1e-6',
        all_H1_H5_H10_recipes_profiles_full_task_and_contact_ranking_compared=True,
        teacher_student_source_objectives_data_optimizer_and_pending_state_unchanged=True,
        actual_optimizer_updates_created_by_qualification=0,epoch=time.time())
    if sha(D/'fused_training_executor_v101.py')!=sha(P/'fused_training_executor_v101.py') or sha(D/'fused_tiny_qp_candidate_v76.py')!=sha(P/'fused_tiny_qp_candidate_v76.py'):
        raise RuntimeError('Candidate differs from the fully qualified source')
    old=read(Q/'OWNER_STATUS.json')
    if read(Q/'fit/status.json').get('complete'):
        write('HANDOFF_STATUS',dict(phase='QAT_already_completed_no_handoff_needed'))
        return False
    owner=process(old['pid'])
    worker=process(old['worker_pid'])
    if not owner or b'fixed10_qat_owner_v56.py' not in owner['cmdline']:
        raise RuntimeError('Only the registered old owned supervisor may be adopted')
    if not worker or worker['state']=='Z' or b'source-chain-contract-v56/train_task_qat.py' not in worker['cmdline'] or b'--stage fit' not in worker['cmdline'].replace(b'\x00',b' '):
        raise RuntimeError('No verified currently running bounded QAT worker to adopt')
    owner_source=Q/'fixed10_qat_owner_v56.py'
    expected=read(D/'PREPARED.json')['old_owner_source_sha256']
    if sha(owner_source)!=expected or b'signal.signal' in owner_source.read_bytes():
        raise RuntimeError('Old supervisor signal handling no longer matches the reviewed source')
    write('TRAINING_ADMISSION',admission)
    note=dict(phase='adopting_owned_supervisor_running_GPU_worker_retained',old_owner=old,
        old_owner_process={k:v.decode(errors='replace') if isinstance(v,bytes) else v for k,v in owner.items()},
        GPU_worker={k:v.decode(errors='replace') if isinstance(v,bytes) else v for k,v in worker.items()},
        GPU_worker_interrupted=False,admission=admission)
    write('HANDOFF_STATUS',note)
    # SIGTERM is sent only to the verified Python supervisor PID, never the
    # process group or its GPU child. Its default disposition leaves the child
    # running. The new owner waits for that same child to finish naturally.
    check=process(old['pid'])
    if check is None or check['start_ticks']!=owner['start_ticks'] or check['cmdline']!=owner['cmdline']:
        raise RuntimeError('Supervisor identity changed before adoption')
    os.kill(old['pid'],signal.SIGTERM)
    until=time.time()+7800
    while time.time()<until:
        current=process(old['worker_pid'])
        if current is None or current['state']=='Z':
            break
        if current['start_ticks']!=worker['start_ticks'] or current['cmdline']!=worker['cmdline']:
            raise RuntimeError('Adopted GPU worker identity changed')
        actual=read(Q/'fit/status.json')
        value=dict(pid=os.getpid(),epoch=time.time(),phase='QAT_original_bounded_worker_adopted_running',
            worker_pid=old['worker_pid'],stage='fit',gpu=old['gpu'],actual_status=actual,
            teacher=old['teacher'],handoff=str(D/'HANDOFF_STATUS.json'))
        temporary=Q/'OWNER_STATUS.pending'
        temporary.write_text(json.dumps(value,indent=2)+'\n')
        temporary.replace(Q/'OWNER_STATUS.json')
        time.sleep(10)
    else:
        raise TimeoutError('Adopted GPU worker did not reach its bounded resume boundary; it was not killed')
    actual=read(Q/'fit/status.json')
    if actual['phase'] not in ['bounded_incomplete','complete']:
        raise RuntimeError('Original GPU worker did not save a clean bounded resume:'+str(actual.get('error',actual['phase'])))
    if not (Q/'fit/paired-resume.pt').exists():
        raise RuntimeError('Missing actual paired resume checkpoint')
    write('HANDOFF_STATUS',dict(phase='clean_original_block_completed_ready_for_qualified_resume',
        actual_status=actual,paired_resume=binding(Q/'fit/paired-resume.pt'),GPU_worker_interrupted=False,
        old_owner_pid=old['pid'],adopted_worker_pid=old['worker_pid']))
    return True
