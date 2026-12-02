"""Use a current teacher and actually committed TRAIN batches for AD QA.

The newest owned M0 block is interrupted gracefully, retaining all committed
updates and its checkpoint. A2 continues. A replacement scheduling owner is
always started after QA; a short bounded gate permits immediate adoption of
the qualified backend before another long block starts.
"""
from pathlib import Path
import fcntl,hashlib,json,os,shutil,signal,subprocess,time,traceback
B=Path('/opt/qawm-contact');T=B/'round11/matched-contact-campaign-v5-visual-reference'
ROOT=Path(__file__).resolve().parent;PY=str(B/'envs/train/bin/python')
state=dict(phase='preflight',pid=os.getpid(),formal_training_updates=0)
parent=None;parent_command=None;worker=None;child=None;paused=False;interrupted=False
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(**v):
    state.update(v,epoch=time.time());p=ROOT/'OWNER.pending';p.write_text(json.dumps(state,indent=2));p.replace(ROOT/'OWNER.json')
def argv(pid):
    try:return [v.decode() for v in Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0') if v]
    except (FileNotFoundError,ProcessLookupError):return []
def apps():
    uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    return [x for x in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines() if x.split(',')[0].strip()==uuid]
def stop(*_):raise KeyboardInterrupt('Bounded current-checkpoint adjoint QA interrupted')
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGALRM,stop);signal.alarm(3*3600)
save()
try:
    manifest=read(ROOT/'SOURCE_MANIFEST.json')
    for name,digest in manifest['files'].items():assert sha(ROOT/name)==digest,name
    candidates=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        args=argv(int(p.parent.name))
        if str(T/'matched_experiment_owner_v13_exact_graph.py') in args and args[-1:]==['M0']:candidates.append((int(p.parent.name),args))
    assert len(candidates)==1
    parent,parent_command=candidates[0]
    current=read(T/'runs/M0/seed0/H10/status.json');worker=current['pid'];worker_command=argv(worker)
    assert '--variant' in worker_command and worker_command[worker_command.index('--variant')+1]=='M0'
    assert str(T/'runs/M0/seed0/H10') in worker_command
    save(phase='checkpoint_preserving_interrupt_requested',scheduler_pid=parent,training_worker_pid=worker,
        previous_worker_command=worker_command,previous_scheduler_command=parent_command)
    os.kill(parent,signal.SIGSTOP);paused=True
    os.kill(worker,signal.SIGINT);interrupted=True
    deadline=time.time()+300
    while argv(worker)==worker_command and time.time()<deadline:time.sleep(1)
    if argv(worker)==worker_command:raise RuntimeError('Graceful worker teardown still pending; no second GPU worker launched')
    finished=read(T/'runs/M0/seed0/H10/status.json')
    if finished.get('phase')=='failed' and finished.get('error')!='KeyboardInterrupt()':raise RuntimeError('Unexpected trainer error:'+str(finished))
    checkpoint=T/'runs/M0/seed0/H10/checkpoint.pt'
    permit=checkpoint.parent/'CONTROLLED_RESUME.json'
    if permit.exists():shutil.copy2(permit,ROOT/'previous-controlled-resume.json')
    permit.write_text(json.dumps(dict(interrupted_worker_pid=worker,checkpoint_sha256=sha(checkpoint),
        reason='Current committed TRAIN batches replace a baseline-invalid old H5 fixture for full B4/H10 adjoint QA; source/data/NN/optimizer and budgets unchanged',epoch=time.time()),indent=2))
    # Freeze the true last committed state after controlled teardown.
    os.link(checkpoint,ROOT/'checkpoint.pt')
    import torch
    payload=torch.load(ROOT/'checkpoint.pt',map_location='cpu',weights_only=True)
    actual=payload['resume']['phase_updates'];assert actual['H10']<100 and actual['H10']>=17
    rows=[json.loads(x) for x in (checkpoint.parent/'training.jsonl').read_text().splitlines()]
    rows=[r for r in rows if r.get('optimizer_committed') and r.get('phase_updates_after',1000)<=actual['H10']]
    packs=[]
    for row in rows[::-1]:
        keys=list(zip(row['episode_id'],row['frame_or_start']))
        if len(keys)==4 and len(set(keys))==4 and keys not in packs:packs.append(keys)
        if len(packs)>=4:break
    assert packs
    binding=read(ROOT/'BINDINGS.json');binding.update(checkpoint=dict(path=str(ROOT/'checkpoint.pt'),sha256=sha(ROOT/'checkpoint.pt')),
        actual_parent_phase_updates=actual,fixture_selection='Most recent committed B4 TRAIN windows, accepted on reference validity only; failed fixtures retained')
    save(phase='waiting_actual_GPU0_teardown',actual_parent_updates=actual,fixture_packs=packs)
    del payload
    with (B/'leases/gpu0.lock').open('a+') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        deadline=time.time()+120
        while apps() and time.time()<deadline:time.sleep(2)
        if apps():raise RuntimeError('GPU0 CUDA teardown still pending')
        selected=None;failures=[]
        for index,keys in enumerate(packs):
            attempt=ROOT/('fixture'+str(index));attempt.mkdir()
            bound=dict(binding,fixture_keys=keys)
            (attempt/'BINDINGS.json').write_text(json.dumps(bound,indent=2))
            accepted=True
            for role in ['reference','candidate']:
                cmd=[PY,'-u',str(B/'round11/canonical-runtime-v18-stable-RGB-contact-likelihood/run_canonical_backend.py'),
                    str(ROOT/'full_B4_validation.py'),'--model-source',str(T/'source'),
                    '--runtime',str(B/'round11/integrated-release-v7-margin2'),'--output',str(attempt/role),'--projection-variant',role]
                child=subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2'),
                    stdout=(attempt/(role+'.log')).open('ab'),stderr=subprocess.STDOUT)
                save(phase='full_B4_H10_validation_running',variant=role,fixture_index=index,fixture_keys=keys,
                    validation_worker_pid=child.pid,actual_parent_updates=actual)
                rc=child.wait(timeout=1800)
                deadline=time.time()+120
                while apps() and time.time()<deadline:time.sleep(2)
                if apps():raise RuntimeError('QA CUDA teardown pending')
                if rc:
                    status=read(attempt/role/'status.json')
                    if role=='reference' and 'Full training objective rejected selected windows' in status.get('error',''):
                        failures.append(dict(index=index,keys=keys,reference_error=status['error']));accepted=False;break
                    raise RuntimeError('Actual numerical worker failed:'+role+':'+str(status.get('error')))
            if not accepted:continue
            shutil.copy2(ROOT/'compare_selected_adjoint_full_B4.py',attempt/'compare_selected_adjoint_full_B4.py')
            shutil.copy2(ROOT/'selected_normal_adjoint_candidate.py',attempt/'selected_normal_adjoint_candidate.py')
            check=subprocess.run([PY,str(attempt/'compare_selected_adjoint_full_B4.py')],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),
                stdout=(attempt/'comparison.log').open('ab'),stderr=subprocess.STDOUT,timeout=120)
            proof=read(attempt/'FULL_B4_ADMISSION.json')
            # Numerical disagreement is terminal; do not search for an easier
            # passing candidate comparison after observing its gradients.
            selected=attempt
            proof.update(actual_parent_phase_updates=actual,selected_fixture_keys=keys,failed_reference_fixtures=failures,
                fixture_binding_sha256=sha(attempt/'BINDINGS.json'),fixture_selection_split='train_only')
            (ROOT/'FULL_B4_ADMISSION.json').write_text(json.dumps(proof,indent=2))
            for role in ['reference','candidate']:(ROOT/role).symlink_to(attempt/role,target_is_directory=True)
            save(phase='qualification_complete_training_backend_unchanged',comparison_returncode=check.returncode,
                admission=proof,formal_training_updates=0)
            break
        if selected is None:raise RuntimeError('No reference-valid committed TRAIN fixture; all failed attempts retained')
except BaseException as error:
    save(phase='qualification_stopped',error=repr(error),traceback=traceback.format_exc());raise
finally:
    if child is not None and child.poll() is None:
        child.terminate()
        try:child.wait(timeout=30)
        except subprocess.TimeoutExpired:child.kill();child.wait()
    if paused and argv(parent)==parent_command:
        if interrupted and not argv(worker):
            qualified=(ROOT/'FULL_B4_ADMISSION.json').exists() and read(ROOT/'FULL_B4_ADMISSION.json').get('phase')=='qualified_for_adoption_review'
            if qualified:
                gate=T/'operations/exact-normal-v17-native-and-loss-maintenance.json'
                if gate.exists():shutil.copy2(gate,ROOT/'previous-maintenance-gate.json')
                gate.write_text(json.dumps(dict(phase='awaiting_admitted_selected_adjoint_handoff',deadline_epoch=time.time()+180,
                    root=str(ROOT),old_backend_usable=True,automatic_fallback_seconds=180),indent=2))
                subprocess.Popen([PY,str(ROOT/'adoption_gate_watchdog.py')],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),
                    stdout=(ROOT/'gate-watchdog.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
            os.kill(parent,signal.SIGTERM);os.kill(parent,signal.SIGCONT)
            deadline=time.time()+10
            while argv(parent)==parent_command and time.time()<deadline:time.sleep(.1)
            replacement=subprocess.Popen(parent_command,stdout=(ROOT/'resumed-original-owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
            state.update(scheduler_resumed=True,resumed_scheduler_pid=replacement.pid,
                resumption_mode='replacement_same_v13_owner_with_actual_checkpoint_and_permit',adoption_gate=qualified)
        else:
            os.kill(parent,signal.SIGCONT);state.update(scheduler_resumed=True,resumed_scheduler_pid=parent)
    save()
