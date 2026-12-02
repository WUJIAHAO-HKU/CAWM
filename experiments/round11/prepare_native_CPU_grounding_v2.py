"""Prepare CPU-only seed training alongside explicitly untimed development."""
from pathlib import Path

HERE=Path(__file__).resolve().parent
text=(HERE/'native_CPU_grounding_owner.py').read_text(encoding='utf-8')
text=text.replace('"""Own-seed CPU training while the native GPU is genuinely idle.\n\nThe native lease prevents concurrent latency measurement. An actual completed\nmain teacher always preempts these resumable CPU jobs. No GPU context is made.\n"""', '''"""Resume real fitting seeds on CPU, preserving the frozen trainer and RNG.

An explicitly development-only native execution may overlap. Its contended
wall times are not admissible inference benchmarks. Formal-teacher export or a
quiescence request preempts these resumable CPU jobs before formal profiling.
No CUDA context or native GPU lease is acquired.
"""''')
text=text.replace("def teacher_ready():return any(R.glob('matched-M0-transfer-v*/EXPORT.json'))", "def teacher_ready():return any(R.glob('matched-M0-transfer-v*/EXPORT.json')) or (D/'FORMAL_GPU_QUIESCENCE_REQUEST.json').exists()")
start=text.index('def get_idle_lease():')
end=text.index('def compare_steps():',start)
replacement='''def memory_available():
    base=Path('/sys/fs/cgroup/memory')
    limit=int((base/'memory.limit_in_bytes').read_text())
    used=int((base/'memory.usage_in_bytes').read_text())
    stats=dict(line.split() for line in (base/'memory.stat').read_text().splitlines())
    inactive=int(stats.get('total_inactive_file',stats.get('inactive_file','0')))
    return max(0,limit-used+inactive)
def development_or_idle():
    if not apps():return True
    processes=[]
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=[x.decode() for x in path.read_bytes().split(b'\\0') if x]
        except (OSError,UnicodeDecodeError):continue
        if any(x.endswith('/run_diagnostic_native.py') for x in args):
            if '--plan' not in args:return False
            plan=Path(args[args.index('--plan')+1]);status=plan.parent/'seed202610902/status.json'
            if not status.exists() or read(status).get('scope')!='development_diagnostic_execution':return False
            if 'M0-H5-contact-consistent-native-v1' not in str(plan):return False
            processes.append(int(path.parent.name))
    return len(processes)==1
def get_idle_lease():
    # CPU-only coordination file. This is deliberately not the GPU lease.
    lease=(D/'cpu-resources.lock').open('a+')
    while True:
        slots,quota=cpu_capacity();available=memory_available()
        if slots and not teacher_ready() and development_or_idle() and available>=16*1024**3:
            fcntl.flock(lease,fcntl.LOCK_EX)
            return lease
        save(phase='awaiting_CPU_capacity_or_formal_profile_quiescence',actual_CPU_quota_cores=quota,
             worker_slots=slots,memory_available_including_inactive_file=available,
             actual_completed_teacher_has_priority=teacher_ready(),completed=completed)
        time.sleep(15)
'''
text=text[:start]+replacement+text[end:]
text=text.replace("if teacher_ready() or apps() or len(children)>slots:", "if teacher_ready() or not development_or_idle() or len(children)>slots or memory_available()<8*1024**3:")
text=text.replace("                    for job in jobs:\n", "                    # Reserve at least 8 GiB and budget 4 GiB per newly launched worker.\n                    slots=min(slots,len(children)+max(0,int((memory_available()-8*1024**3)//(4*1024**3))))\n                    for job in jobs:\n")
text=text.replace('native_GPU_idle_lease_owned=True,', 'native_GPU_idle_lease_owned=False,CPU_only_execution=True,contended_development_timings_excluded_from_formal_benchmarks=True,')
text=text.replace("state=dict(phase='await_native_GPU_idle_for_CPU_equivalence'", "state=dict(phase='await_CPU_resource_admission_and_patch_equivalence'")
text=text.replace('torch=tm;torch.set_num_threads(1)', 'torch=tm;torch.set_num_threads(1)\n    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])')
text=text.replace("probe=D/'qualification';assert not (probe/'RESULT.json').exists()", "probe=D/'qualification'")
old="""            child=subprocess.Popen([PY,'-u',str(probe/'probe.py')],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(B/'source-v4-kernel5'),OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='3'),stdout=(probe/'probe.log').open('ab'),stderr=subprocess.STDOUT)
            save(phase='same_B16_CPU_execution_qualification_running',qualification_pid=child.pid)
            rc=child.wait(timeout=180);assert rc==0 and (probe/'RESULT.json').exists(),'Native CPU execution qualification failed'
"""
assert text.count(old)==1
text=text.replace(old,"""            if not (probe/'RESULT.json').exists():
                child=subprocess.Popen([PY,'-u',str(probe/'probe.py')],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(B/'source-v4-kernel5'),OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='3'),stdout=(probe/'probe.log').open('ab'),stderr=subprocess.STDOUT)
                save(phase='same_B16_CPU_execution_qualification_running',qualification_pid=child.pid)
                rc=child.wait(timeout=180);assert rc==0 and (probe/'RESULT.json').exists(),'Native CPU execution qualification failed'
            else:
                proof=read(probe/'RESULT.json')
                assert proof['actual_engineering_optimizer_updates']==1 and proof['formal_optimizer_updates']==0
                save(phase='compare_preserved_actual_CPU_step_without_repeating_it')
""",1)
text=text.replace("        save()\n        lease=get_idle_lease()", "        save()\n        trial=R/'M0-H5-contact-consistent-native-v1'\n        (trial/'CPU_RESOURCE_CONTENTION.json').write_text(json.dumps(dict(epoch=time.time(),CPU_owner_pid=os.getpid(),CPU_only=True,native_trial_is_development=True,all_contended_timings_ineligible_for_formal_latency=True),indent=2))\n        lease=get_idle_lease()",1)
compile(text,'native_CPU_grounding_owner_v2.py','exec')
(HERE/'native_CPU_grounding_owner_v2.py').write_text(text,encoding='utf-8')
print('Prepared CPU-only resource amendment; scientific training recipe unchanged.')
