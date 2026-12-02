#!/usr/bin/env python3
"""Queue all packaged native baselines behind existing jobs, without preemption.

The queue/watchdog import no GPU framework. Native qualification, checkpoint
readback, profiling and simulator workers start only after dependency exit and
exclusive idle-GPU admission. New run sources are frozen copies.
"""
from pathlib import Path
import argparse
import collections
import contextlib
from datetime import datetime
import errno
import fcntl
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

ROOT = Path('/opt/data/private/qawm_assembly')
PACKAGE = ROOT/'baseline/checkpoint-packages/completed-baselines-20261025'
OLD = ROOT/'baseline/evaluation/completed-packages-20261025-201541'
SELF = Path(__file__).absolute()
FROZEN_LAUNCHER = 'baseline_queue.py'
LEASE = Path('/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock')
TASK = 'Insert the peg into the socket.'
FINAL_PHASES = {'complete', 'complete_with_package_failures', 'failed', 'budget_ended', 'needs_attention'}
RETRYABLE_IO = {errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.EAGAIN}
CONTROL_BASE = Path('/tmp/qawm-all-baselines-20261026')
DP_DEPENDENCIES = ROOT/'baseline/runtime-deps/dp-20261027/python-site'
CONTROL_FILES = {'protocol.json', 'active-protocol.json', 'status.json', 'watchdog-status.json',
                 'processes.json', 'launch.json', 'GPU-admission.json', 'comparison-report.json',
                 'resource-summary.json', 'reporter-error.json'}
MANDATORY_SHARED = {'protocol.json', 'active-protocol.json', 'GPU-admission.json'}


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def retry_io(operation, attempts=8):
    for index in range(attempts):
        try:
            return operation()
        except OSError as error:
            if error.errno not in RETRYABLE_IO or index+1 == attempts:
                raise
            time.sleep(min(2., .25*(index+1)))


def control_root(root):
    return CONTROL_BASE/hashlib.sha256(str(Path(root).absolute()).encode()).hexdigest()[:16]


def local_mirror(path):
    path = Path(path)
    if path.name in CONTROL_FILES and path.parent.name.startswith('all-packages-smol-exec1-'):
        return control_root(path.parent)/path.name
    return None


def exists(path):
    try:
        retry_io(lambda: Path(path).stat())
        return True
    except FileNotFoundError:
        return False


def read(path):
    path = Path(path)
    mirror = local_mirror(path)
    if mirror is not None and mirror.exists():
        return json.loads(mirror.read_text())
    try:
        return json.loads(retry_io(path.read_text))
    except FileNotFoundError:
        return {}


def atomic_text(path, text):
    path = Path(path)
    def operation():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name+f'.{os.getpid()}.{time.time_ns()}.tmp')
        try:
            temp.write_text(text)
            os.replace(temp, path)
        finally:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
    retry_io(operation)


def io_event(root, operation, error):
    local = control_root(root)
    local.mkdir(parents=True, exist_ok=True)
    with (local/'filesystem-events.jsonl').open('a') as f:
        f.write(json.dumps(dict(local=now(), operation=operation, error=repr(error)))+'\n')


def safe_publish(root):
    try:
        publish(root)
    except OSError as error:
        if error.errno not in RETRYABLE_IO:
            raise
        io_event(root, 'publish', error)


def write(path, value):
    path = Path(path)
    content = json.dumps(value, indent=2)+'\n'
    mirror = local_mirror(path)
    if mirror is not None:
        atomic_text(mirror, content)
    try:
        atomic_text(path, content)
    except OSError as error:
        if mirror is None or path.name in MANDATORY_SHARED or error.errno not in RETRYABLE_IO:
            raise
        io_event(path.parent, 'mirror '+path.name, error)


def digest(path):
    def operation():
        h = hashlib.sha256()
        with Path(path).open('rb') as f:
            for block in iter(lambda: f.read(8*1024*1024), b''):
                h.update(block)
        return h.hexdigest()
    return retry_io(operation)


def state(root, phase, **extra):
    write(root/'status.json', dict(phase=phase, updated_local=now(), **extra))


def gpu():
    a = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=20)
    b = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True, timeout=20)
    if a.returncode or b.returncode:
        return dict(idle=False, error=a.stderr+b.stderr)
    memory, util = map(float, a.stdout.strip().splitlines()[0].split(','))
    pids = [int(x) for x in b.stdout.split() if x.isdigit()]
    return dict(idle=not pids and memory < 512 and util <= 5,
                memory_MiB=memory, utilization_percent=util, compute_pids=pids)


def same_process(pid, created):
    import psutil
    try:
        p = psutil.Process(pid)
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE and abs(p.create_time()-created) < .001
    except psutil.NoSuchProcess:
        return False


def pending_dependencies(protocol):
    import psutil
    pending = []
    for dependency in protocol['dependencies']:
        alive = [x for x in dependency['anchors'] if same_process(x['pid'], x['create_time'])]
        # The complete job owns priority, including its quiet inter-worker gaps.
        # Also find a reparented worker that still names the dependency run.
        related = []
        for process in psutil.process_iter(['pid', 'create_time', 'cmdline']):
            try:
                argv = process.info['cmdline'] or []
                if any(arg == dependency['root'] or arg.startswith(dependency['root']+'/') for arg in argv) and process.pid != os.getpid():
                    related.append(dict(pid=process.pid, create_time=process.info['create_time']))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        terminal_records = [read(path) for path in dependency.get('terminal_status_paths',
                            [str(Path(dependency['root'])/'watchdog-status.json')])]
        terminal_phases = [record.get('phase') for record in terminal_records if record]
        incomplete_audits = [path for path in dependency.get('completion_audits', [])
                             if read(path).get('complete') is not True]
        if dependency.get('require_success'):
            finished = bool(terminal_phases) and all(phase == 'complete' for phase in terminal_phases) and not incomplete_audits
        else:
            finished = bool(terminal_phases) and all(phase in FINAL_PHASES for phase in terminal_phases)
        if alive or related or not finished:
            pending.append(dict(root=dependency['root'], alive_anchors=alive,
                                remaining_workers=related, terminal_phases=terminal_phases,
                                require_success=dependency.get('require_success', False),
                                incomplete_completion_audits=incomplete_audits))
    return pending


def capture_dependency(root, *, require_success=False):
    """Pin a whole campaign, including its guardian and child completion gates."""
    import psutil
    root = Path(root).absolute()
    processes = read(root/'processes.json')
    launch = read(root/'launch.json')
    anchors = []
    for label in ['watchdog', 'coordinator', 'guardian']:
        pid = processes.get(label+'_pid')
        created = processes.get(label+'_create_time')
        if label == 'watchdog' and not pid:
            pid = launch.get('pid', launch.get('watchdog_pid'))
            created = launch.get('create_time', launch.get('watchdog_create_time'))
        if not pid:
            continue
        try:
            process = psutil.Process(pid)
            if created is None:
                argv = process.cmdline()
                if str(root) not in argv:
                    continue
                created = process.create_time()
            if same_process(pid, created):
                anchors.append(dict(role=label, pid=pid, create_time=created))
        except psutil.NoSuchProcess:
            continue
    terminal_paths = [str(root/'watchdog-status.json')]
    local = processes.get('local_monitor_root')
    if not local and launch.get('local_watchdog_log'):
        local = str(Path(launch['local_watchdog_log']).parent)
    if local:
        terminal_paths.append(str(Path(local)/'watchdog-status.json'))
    audits = []
    if require_success:
        previous = read(root/'protocol.json')
        if not previous:
            raise ValueError('Required predecessor campaign protocol is unavailable: '+str(root))
        audits = [str(root/'completion-audit.json')]
        audits += [str(Path(child)/'completion-audit.json') for child in previous.get('children', [])]
    return dict(root=str(root), anchors=anchors, terminal_status_paths=terminal_paths,
                require_success=require_success, completion_audits=audits,
                reason='User-requested whole campaign completion before baseline GPU admission')


def verify(protocol):
    changed = [p for p, expected in protocol['guard_files'].items() if digest(p) != expected]
    if changed:
        raise RuntimeError('Frozen evaluation source or contract changed: '+str(changed))


def stop_check(root, protocol, *, queued=False):
    deadline = protocol['queue_deadline_epoch'] if queued else protocol['deadline_epoch']
    if time.time() > deadline-60:
        raise TimeoutError('Frozen queue/active deadline reached')
    if stop_requested(root):
        raise KeyboardInterrupt('User stop-request; never auto-restart')


def stop_requested(root):
    return (control_root(root)/'stop-request').exists() or exists(root/'stop-request')


def event(root, record):
    with (root/'events.jsonl').open('a') as f:
        f.write(json.dumps(dict(local=now(), **record))+'\n')


def prepare(after_runs=(), *, paused=False):
    import psutil
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d-%H%M%S')
    root = ROOT/'baseline/evaluation'/f'all-packages-smol-exec1-{stamp}'
    root.mkdir(exist_ok=False)
    for folder in ['runtime', 'inputs', 'logs', 'preparation', 'standalone/profiles', 'case-records', 'package-status', 'failures']:
        (root/folder).mkdir(parents=True)
    runtime = root/'runtime'
    (runtime/FROZEN_LAUNCHER).write_bytes(SELF.read_bytes())
    (runtime/'native_baselines.py').write_bytes((ROOT/'scripts/mini_packaged_baseline_runtime_20261026.py').read_bytes())
    (runtime/'diffusion_baseline.py').write_bytes((ROOT/'scripts/mini_packaged_diffusion_runtime_20261027.py').read_bytes())
    if not (DP_DEPENDENCIES/'diffusers').is_dir():
        raise RuntimeError('Prepare the isolated DP dependencies before freezing this evaluation')
    (runtime/'dp-python-site').symlink_to(DP_DEPENDENCIES, target_is_directory=True)
    for name in ['lerobot-source', 'python-site', 'smolvlm-backbone']:
        (runtime/name).symlink_to(OLD/'runtime'/name, target_is_directory=True)
    # The preserved native Smol loader reads its revision from this per-run path.
    (root/'preparation/lerobot-source.json').write_bytes((OLD/'preparation/lerobot-source.json').read_bytes())
    manifest = read(PACKAGE/'manifest.json')
    by_path = {x['path']: x for x in manifest['files']}
    (root/'inputs/package-manifest.json').write_bytes((PACKAGE/'manifest.json').read_bytes())
    packages = {}

    def descriptor(name, family, relative, **fields):
        path = PACKAGE/relative
        if path.is_file():
            record = by_path[relative]
            assert path.stat().st_size == record['bytes']
            sha = record['sha256']
        else:
            records = [dict(path=x['path'], bytes=x['bytes'], sha256=x['sha256'])
                       for x in manifest['files'] if x['path'].startswith(relative+'/')]
            assert records
            sha = hashlib.sha256(json.dumps(sorted(records, key=lambda x:x['path']), sort_keys=True).encode()).hexdigest()
        packages[name] = dict(family=family, path=str(path), sha256=sha, **fields)

    # User rule: one validation-best checkpoint/family; final only if no best.
    # ACT seed0 is fixed by convention, without comparing SR or seed losses.
    descriptor('SmolVLA_validation8000_E1', 'smolvla', 'smolvla/best-validation-step-08000/best.pt',
               step=8000, fitting_seed=1000, checkpoint_training_updates=8000, predicted_horizon=50, execution_length=1,
               checkpoint_selection='Minimum validation objective')
    for seed in [0]:
        result = read(PACKAGE/f'act/seed-{seed}/metadata/training-result.json')
        for kind in ['best']:
            epoch = result['best_epoch']
            descriptor(f'ACT_seed{seed}_{kind}', 'act', f'act/seed-{seed}/checkpoints/{kind}.pt',
                       fitting_seed=seed, checkpoint_kind=kind, checkpoint_epoch=epoch,
                       checkpoint_training_updates=epoch*525, predicted_horizon=100, execution_length=1,
                       temporal_aggregation=True, checkpoint_selection='Minimum validation objective; fixed seed0')
    for method, horizon in [('pi0', 50), ('pi05', 10)]:
        descriptor(f'{method}_final29999', method, f'{method}/final-step-29999',
                   step=29999, fitting_seed=42, checkpoint_training_updates=30000,
                   predicted_horizon=horizon, execution_length=horizon,
                   checkpoint_selection='Final; no validation-selected best')
    # DP checkpoint selection is frozen from offline EMA loss, before any new SR.
    for kind, step in [('best', 91515)]:
        receipt = read(PACKAGE/f'dp/metadata/training/checkpoints/{"best" if kind == "best" else "latest"}.json')
        relative = f'dp/{kind}-step-{step:09d}/restart-step-{step:09d}.ckpt'
        if (receipt['updates'], receipt['sha256'], receipt['bytes']) != (
                step, by_path[relative]['sha256'], by_path[relative]['bytes']):
            raise ValueError('DP writer receipt and package manifest disagree')
        descriptor(f'DP_{kind}{step}_EMA', 'dp', relative, fitting_seed=42, checkpoint_kind=kind,
                   checkpoint_training_updates=step, full_training_run_updates=189131,
                   planned_training_updates=1000000, training_stopped_before_target=True,
                   checkpoint_selection='Minimum held-out EMA diffusion loss' if kind == 'best' else 'Last before configured validation-loss pause',
                   inference_weights='ema_model', precision='FP32', predicted_horizon=16,
                   observation_steps=2, returned_action_chunk=8, execution_length=8,
                   denoising_steps=100)
    # These small original sources can be checked without loading any weights.
    adapter_checks = []
    for method in ['pi0', 'pi05']:
        pins = read(PACKAGE/method/'metadata/source-pins.json')
        for filename in ['mini_data.py', 'pi_adapter.py']:
            expected = [value for path, value in pins.items() if path.endswith('/'+filename)]
            path = PACKAGE/method/'adapters'/filename
            actual = digest(path)
            if actual not in expected:
                raise ValueError('Original adapter source pin mismatch: '+str(path))
            adapter_checks.append(dict(path=str(path), sha256=actual, original_training_pin_matches=True))
    dependencies = []
    pointer = read(ROOT/'Mini/new_data/current-low-high-PPO.json')
    if pointer:
        dep_root = Path(pointer['root'])
        dependency = capture_dependency(dep_root)
        if pending_dependencies({'dependencies':[dependency]}):
            dependencies.append(dependency)
    # Explicit predecessors are recorded even if they finish during preparation.
    # Their successful parent/child audits remain the admission condition.
    for location in dict.fromkeys(str(Path(p).absolute()) for p in after_runs):
        dependencies = [d for d in dependencies if d['root'] != location]
        dependencies.append(capture_dependency(location, require_success=True))
    old_protocol = read(OLD/'active-protocol.json')
    for group in old_protocol['groups']:
        (root/'inputs'/f'evaluation-{group}.yaml').write_bytes((OLD/'inputs'/f'evaluation-{group}.yaml').read_bytes())
    protocol = dict(
        version='native-baselines-20261027-v8-native-output-HDF5-lock-safe', created_local=now(),
        HDF5_USE_FILE_LOCKING='FALSE',
        artifact_output_scope='Original baseline-only evaluator output boundary; private single-writer run directories',
        frozen_launcher_name=FROZEN_LAUNCHER,
        import_contract='Frozen launcher must not shadow the Python standard-library queue module',
        checkpoint_selection_rule='One checkpoint/family:validation-best if available,otherwise final',
        ACT_seed_selection='Seed0 fixed by convention; no comparison of seed SR/validation losses',
        fitting_seed_reporting='One frozen checkpoint/family; no across-seed mean or sample SD',
        package_root=str(PACKAGE), packages=packages, package_order=list(packages),
        dependencies=dependencies, shared_GPU_lease=str(LEASE), no_preemption=True,
        explicitly_requested_after_runs=[str(Path(p).absolute()) for p in after_runs],
        no_GPU_framework_import_before_admission=True, defer_large_checkpoint_readback_until_admission=True,
        groups=old_protocol['groups'], reset_references=old_protocol['reset_references'],
        episodes_per_package=128, decisions_per_episode=100, physics_hz=120, control_hz=10,
        primary='old_detector_success', SR_scope='Previously inspected paired development1215030000/1',
        new_training_updates=0, maximum_scored_episodes=128*len(packages), maximum_physical_cases=2*len(packages),
        profile_timing_repetitions=3, memory_repetitions=1, replay_episodes=16,
        replay_decisions=100, prediction_warmups=10, profile_seed=202610314,
        replay_source=old_protocol['replay_source'], maximum_queue_seconds=48*3600,
        queue_deadline_epoch=time.time()+48*3600, maximum_active_seconds=24*3600,
        worker_timeout_seconds=3*3600, automatic_restart=False, retries_per_stage=0,
        qualification='4 independent contexts x100 changing training observations,3 repeat/order passes; '
                      'native full pipeline parity for100 actions;64-context2-action order test; all weights/normalizers unchanged',
        model_settings='Smol generate50/execute1;ACT100 queries with native temporal aggregation every action; '
                       'pi0 native50 and pi05 native10;10 OpenPI/Smol flow steps; '
                       'DP EMA FP32,horizon16,2 observations,execute8,100 native DDPM steps',
        input_scope='All new VLA/ACT packages:RGB +14 joint/estimated-socket values; WAM reference42; '
                    'no exact pose/goal/outcome crosses model boundary',
        timing_scope='Smol prepared-GPU full policy plus full host. ACT/OpenPI/DP native full-host policy '
                     'plus synchronized prepared-model subset. CPU normalization/tokenization/aggregation and '
                     'H2D/D2H make these scopes different; never label their model-only subset full-policy latency.',
        immutable_package_manifest=str(root/'inputs/package-manifest.json'), guard_files={},
        local_control_root=str(control_root(root)), shared_filesystem_IO_retries=8,
        original_failed_queue_preserved=str(ROOT/'baseline/evaluation/all-packages-smol-exec1-20261026-015400'),
    )
    # Existing Smol dependencies are reused read-only, with their original guards.
    protocol['guard_files'].update(old_protocol['guard_files'])
    sources = [runtime/FROZEN_LAUNCHER, runtime/'native_baselines.py', runtime/'diffusion_baseline.py', PACKAGE/'manifest.json',
               root/'preparation/lerobot-source.json',
               PACKAGE/'dp/config.yaml',
               root/'inputs/package-manifest.json', ROOT/'baseline/evaluation/new-data-20261025/scripts/evaluate_noisy64.py',
               ROOT/'baseline/evaluation/new-data-20261025/scripts/sensor_boundary.py',
               ROOT/'baseline/evaluation/new-data-20261025/data-protocol.json',
               ROOT/'scripts/guard_mini_owned_children_20261020.py']
    sources += list((root/'inputs').glob('*.yaml'))
    sources += [p for p in PACKAGE.rglob('*') if p.is_file() and
                (p.suffix == '.py' or (p.suffix == '.json' and p.stat().st_size < 10*1024*1024))]
    sources += [p for p in DP_DEPENDENCIES.rglob('*') if p.is_file() and
                '__pycache__' not in p.parts and p.suffix != '.pyc']
    for path in dict.fromkeys(sources):
        protocol['guard_files'][str(path.absolute())] = digest(path)
    write(root/'protocol.json', protocol)
    write(root/'preparation/CPU-preparation.json', dict(
        passed=True, packages=len(packages), source_contract_hashes=len(protocol['guard_files']),
        checkpoint_payload_bytes=manifest['total_payload_bytes'], checkpoint_payload_files=len(manifest['files']),
        large_payload_readback='Deferred until dependency exit and exclusive GPU admission',
        existing_jobs_unchanged=True, model_construction=False, GPU_framework_initialized=False))
    write(root/'preparation/original-adapter-source-checks.json', dict(passed=True, checks=adapter_checks))
    state(root, 'paused_by_user' if paused else 'queued_after_current_PPO_and_GPU', pending_dependencies=dependencies,
          packages=len(packages), completed_episodes=0, automatic_restart=False)
    write(ROOT/'Mini/new_data/current-all-baseline-evaluation.json', dict(
        root=str(root), report=str(ROOT/'Mini/doc/ALL_BASELINE_PACKAGE_EVALUATION_20261026.md'),
        monitor='scripts/monitor_mini_all_baselines_20261026.py', paused_by_user=paused))
    write(CONTROL_BASE/'current.json', read(ROOT/'Mini/new_data/current-all-baseline-evaluation.json'))
    safe_publish(root)
    if paused:
        request = dict(requested_local=now(), requested_by='user', automatic_restart=False,
                       scope=f'All {len(packages)} selected packaged baselines; preparation only, no worker launch')
        for marker in [control_root(root)/'stop-request', root/'stop-request']:
            atomic_text(marker, json.dumps(request)+'\n')
        write(root/'watchdog-status.json', dict(phase='paused_by_user', automatic_restart=False,
                                              no_process_launched=True, paused_local=now()))
        return dict(root=str(root), paused_by_user=True, requested_packages=len(packages),
                    planned_SR_episodes=128*len(packages), workers_started=0)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=str(ROOT/'src')+os.pathsep+str(ROOT/'scripts'),
               OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', NUMBA_NUM_THREADS='1')
    with (root/'logs/watchdog.log').open('x') as log:
        child = subprocess.Popen([sys.executable, '-u', str(runtime/FROZEN_LAUNCHER), '--root', str(root), '--watchdog'],
                                 cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True, stdin=subprocess.DEVNULL)
    write(root/'launch.json', dict(watchdog_pid=child.pid, watchdog_create_time=psutil.Process(child.pid).create_time(),
                                   queued_local=now(), no_GPU_context=True, queue_source=str(runtime/FROZEN_LAUNCHER)))
    marker = '\n\n## '+datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%d %B %Y')+': all packaged baseline evaluation queued after active PPO\n\n'
    body = (f'Prepared `{root}`:ACT seed0 validation-best, Smol validation-best with execute1, '
            'pi0/pi0.5 finals and DP EMA validation-best;5 packages×128 episodes,3 timing+1 memory worker/package. '
            'Required predecessor whole-job completion/exit, canonical GPU lease and idle preflight precede all GPU work. '
            'Original sources/checkpoints and previous execute50 results are preserved. '
            'Native input/output parity gates precede SR; no new training or test-based selection. '
            '[Live report](ALL_BASELINE_PACKAGE_EVALUATION_20261026.md).\n')
    past = ROOT/'Mini/doc/past_experiment.md'
    try:
        atomic_text(past, retry_io(past.read_text)+marker+body)
    except OSError as error:
        if error.errno not in RETRYABLE_IO:
            raise
        io_event(root, 'history update', error)
    return dict(root=str(root), **read(root/'launch.json'))


def start_request(after_runs=()):
    """An explicit command creates one fresh run; repeated commands do not duplicate it."""
    CONTROL_BASE.mkdir(parents=True, exist_ok=True)
    with (CONTROL_BASE/'launcher.lock').open('a+') as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(started=False, reason='Another baseline start command is still preparing the queue')
        pointer = read(ROOT/'Mini/new_data/current-all-baseline-evaluation.json')
        if pointer:
            root = Path(pointer['root'])
            processes = read(root/'processes.json')
            launch = read(root/'launch.json')
            live = []
            for key in ['watchdog_pid', 'coordinator_pid']:
                pid = processes.get(key)
                created = processes.get(key.replace('_pid', '_create_time'))
                if pid and created is not None and same_process(pid, created):
                    live.append(pid)
            if not live and launch.get('watchdog_pid') and launch.get('watchdog_create_time') is not None:
                if same_process(launch['watchdog_pid'], launch['watchdog_create_time']):
                    live.append(launch['watchdog_pid'])
            if live:
                existing = read(root/'protocol.json')
                missing = set(map(lambda p:str(Path(p).absolute()), after_runs)) - {d['root'] for d in existing.get('dependencies', [])}
                if missing:
                    raise RuntimeError('An existing frozen queue lacks the requested predecessor: '+str(sorted(missing)))
                return dict(started=False, already_running_or_queued=True, root=str(root), owned_live_pids=live,
                            phase=read(root/'status.json').get('phase'))
        return dict(started=True, **prepare(after_runs))


def pause_current():
    from guard_mini_owned_children_20261020 import register_tree, clean
    pointer_path = ROOT/'Mini/new_data/current-all-baseline-evaluation.json'
    pointer = read(pointer_path)
    if not pointer:
        return dict(paused=True, reason='No packaged baseline queue exists')
    root = Path(pointer['root'])
    request = dict(requested_local=now(), requested_by='user', automatic_restart=False,
                   scope='All packaged baseline evaluations only')
    atomic_text(control_root(root)/'stop-request', json.dumps(request)+'\n')
    try:
        atomic_text(root/'stop-request', json.dumps(request)+'\n')
    except OSError as error:
        if error.errno not in RETRYABLE_IO:
            raise
        io_event(root, 'shared pause marker', error)
    processes = read(root/'processes.json')
    owned = {}
    for key in ['watchdog_pid', 'coordinator_pid']:
        pid = processes.get(key)
        created = processes.get(key.replace('_pid', '_create_time'))
        if pid and created is not None and same_process(pid, created):
            owned[pid] = created
            register_tree(pid, created, owned)
    stopped = clean(owned) if owned else []
    before = read(root/'status.json')
    if before.get('phase') != 'paused_by_user':
        record = control_root(root)/'before-user-pause.json'
        atomic_text(record, json.dumps(before, indent=2)+'\n')
    report = read(root/'comparison-report.json')
    state(root, 'paused_by_user', automatic_restart=False,
          completed_episodes=report.get('completed_episodes',0), previous_phase=before.get('phase'),
          pause_scope='Packaged baselines only; other experiments untouched')
    write(root/'watchdog-status.json', dict(phase='paused_by_user', automatic_restart=False,
                                          paused_local=now(), owned_processes_remaining=False))
    pointer.update(paused_by_user=True, paused_local=now(), local_control_root=str(control_root(root)))
    write(pointer_path, pointer)
    write(CONTROL_BASE/'current.json', pointer)
    safe_publish(root)
    return dict(paused=True, root=str(root), terminated_owned_pids=stopped,
                completed_episodes=report.get('completed_episodes',0), automatic_restart=False)


def integrity(root):
    manifest = read(root/'inputs/package-manifest.json')
    began = time.time()
    for index, row in enumerate(manifest['files']):
        p = PACKAGE/row['path']
        if p.stat().st_size != row['bytes'] or digest(p) != row['sha256']:
            raise ValueError('Package readback failed: '+str(p))
        if index % 20 == 0:
            print(json.dumps(dict(verified=index+1, total=len(manifest['files']))), flush=True)
    write(root/'preparation/package-integrity.json', dict(passed=True, files=len(manifest['files']),
          bytes=manifest['total_payload_bytes'], seconds=time.time()-began, all_payload_sha256_match=True))
    protocol = read(root/'active-protocol.json')
    replay_path = Path(protocol['replay_source'])/'replay-manifest.json'
    replay = read(replay_path)
    for entry in replay['episodes']:
        if digest(entry['path']) != entry['sha256']:
            raise ValueError('Frozen training replay changed: '+entry['path'])
    write(root/'preparation/replay-integrity.json', dict(passed=True, manifest=str(replay_path),
          manifest_sha256=digest(replay_path), training_observations_only=replay['training_observations_only'],
          episodes=replay['episodes']))


def payload(policy, rgb, state_value):
    return dict(rgb=rgb, state=state_value, observation_contract=policy.contract['observation_contract'])


def stats(values):
    from qawm_assembly.mini_eval_metrics import statistics
    return statistics(list(values))


def environment():
    import importlib.metadata
    names = ['torch', 'torchvision', 'numpy', 'jax', 'jaxlib', 'flax', 'orbax-checkpoint', 'transformers',
             'dill', 'diffusers', 'einops', 'zarr', 'numcodecs', 'huggingface-hub']
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    detail = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                            capture_output=True, text=True, timeout=20)
    return dict(hardware=detail.stdout.strip(), software=versions,
                TF32=False, autocast=False, native_precision_preserved=True)


def qualification(root, name):
    import numpy as np
    from native_baselines import backend
    protocol = read(root/'active-protocol.json')
    entries = read(Path(protocol['replay_source'])/'replay-manifest.json')['episodes']
    arrays = []
    for entry in entries[:2]:
        with np.load(entry['path']) as f:
            arrays.append({k:f[k][:100].copy() for k in ['rgb', 'state']})
    policy = backend(root, name, 4)
    seeds = [202610260000+i for i in range(4)]
    before = policy.fingerprint()
    passes = []
    for run in range(3):
        policy.reset(seeds)
        output = []
        for decision in range(100):
            rgb = np.stack([arrays[i%2]['rgb'][decision] for i in range(4)])
            states = np.stack([arrays[i%2]['state'][decision] for i in range(4)])
            output.append(policy.act(payload(policy, rgb, states), TASK,
                                     order=range(3,-1,-1) if run == 2 else None))
            if decision % 10 == 9:
                print(json.dumps(dict(package=name, qualification_pass=run, decisions=decision+1)), flush=True)
        values = np.stack(output)
        assert values.shape == (100,4,6) and values.dtype == np.float32
        assert np.isfinite(values).all() and np.max(np.abs(values)) <= 1
        assert sum(x['generates_chunk'] for x in policy.records) == 4*math.ceil(100/policy.execution_length)
        if passes:
            assert np.array_equal(values, passes[0]), 'Context RNG/history differs across repeat/order'
        passes.append(values)
    reference = policy.native_reference(arrays[0]['rgb'], arrays[0]['state'], seeds[0])
    assert np.array_equal(reference, passes[0][:,0]), 'Native input/output pipeline parity failed'
    # Full cohort width is separately checked without wasting 3x64x100 predictions.
    policy.n = 64
    seeds64 = [202610261000+i for i in range(64)]
    width_passes = []
    for reverse in [False, True]:
        policy.reset(seeds64)
        values = []
        for decision in range(2):
            rgb = np.stack([arrays[i%2]['rgb'][decision] for i in range(64)])
            states = np.stack([arrays[i%2]['state'][decision] for i in range(64)])
            values.append(policy.act(payload(policy, rgb, states), TASK,
                                     order=range(63,-1,-1) if reverse else None))
        width_passes.append(np.stack(values))
    assert np.array_equal(*width_passes), '64-context queues/RNGs are order dependent'
    assert before == policy.fingerprint(), 'Weights or normalization changed'
    np.savez(root/'preparation'/f'qualification-actions-{name}.npz', actions=passes[0])
    write(root/'preparation'/f'qualification-{name}.json', dict(
        passed=True, package=name, long_contexts=4, actions_each=100, repeated_passes=3,
        full_cohort_contexts=64, full_cohort_actions_each=2, repeatable=True,
        context_order_invariant=True, exact_native_pipeline_action_parity=True,
        all_parameters_and_processors_unchanged=True, checkpoint=policy.descriptor,
        parameters=policy.inventory, contract=policy.contract,
        predictions_per100_actions=math.ceil(100/policy.execution_length),
        environment=environment(), observation_source='Training replay only', finished_local=now()))


def profile(root, name, rep, mode):
    import numpy as np
    import torch
    import resource
    from native_baselines import backend
    from qawm_assembly.mini_joint_efficiency import ResidentSampler
    protocol = read(root/'active-protocol.json')
    began = time.time()
    torch.cuda.init()
    sampler = ResidentSampler() if mode == 'memory' else None
    context = sampler.sample() if sampler else None
    policy = backend(root, name, 1)
    loaded = sampler.sample() if sampler else None
    env = environment()
    entries = read(Path(protocol['replay_source'])/'replay-manifest.json')['episodes']
    assert len(entries) == 16
    with np.load(entries[0]['path']) as f:
        warm = {k:f[k][:1].copy() for k in ['rgb', 'state']}
    policy.reset([protocol['profile_seed']])
    policy.act(payload(policy, warm['rgb'], warm['state']))
    cold = policy.records[-1]['inference_ms']
    for index in range(10):
        policy.reset([protocol['profile_seed']+index])
        policy.act(payload(policy, warm['rgb'], warm['state']))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    warmed = sampler.sample() if sampler else None
    samples = []
    if sampler:
        sampler.__enter__()
    try:
        for episode, entry in enumerate(entries):
            with np.load(entry['path']) as f:
                arrays = {k:f[k][:100].copy() for k in ['rgb', 'state']}
            policy.reset([protocol['profile_seed']+10000*rep+episode])
            for decision in range(100):
                policy.act(payload(policy, arrays['rgb'][decision:decision+1], arrays['state'][decision:decision+1]))
            samples.extend(dict(x, episode=episode) for x in policy.records)
            print(json.dumps(dict(package=name, mode=mode, repetition=rep, episodes=episode+1)), flush=True)
    finally:
        if sampler:
            sampler.__exit__(None, None, None)
    expected = 16*math.ceil(100/policy.execution_length)
    assert len(samples) == 1600 and sum(x['generates_chunk'] for x in samples) == expected
    result = dict(case=name, mode=mode, repetition=rep, pid=os.getpid(),
                  started_epoch=began, finished_epoch=time.time(), finished_local=now(),
                  batch_size=1, native_microbatch=1, no_simulator=True,
                  parameters=policy.inventory, contract=policy.contract,
                  checkpoint=policy.descriptor, load_ms=policy.load_ms, cold_call_ms=cold,
                  replay_source=str(Path(protocol['replay_source'])/'replay-manifest.json'),
                  replay_manifest_sha256=digest(Path(protocol['replay_source'])/'replay-manifest.json'),
                  worker_source_sha256=digest(SELF),
                  adapter_source_sha256=digest(root/'runtime/native_baselines.py'),
                  samples=samples, native_chunk=policy.horizon,
                  executed_actions_per_prediction=policy.execution_length,
                  chunk_predictions=expected, queue_reuse_calls=1600-expected,
                  warmups=10, warmup_unit='Full native prediction after independent context reset',
                  environment=env, inference_scope=policy.inference_scope, host_scope=policy.host_scope,
                  strict_prepared_GPU_full_policy_comparable=policy.prepared_gpu_full_policy,
                  prepared_model_scope='Native model forward on transformed GPU input; excludes CPU normalization/tokenization/temporal aggregation; subset only',
                  summary=dict(all_calls=stats(x['inference_ms'] for x in samples),
                               steady=stats(x['inference_ms'] for x in samples if not x['episode_first']),
                               episode_first=stats(x['inference_ms'] for x in samples if x['episode_first']),
                               chunk_generation=stats(x['inference_ms'] for x in samples if x['generates_chunk']),
                               native_action_queue=stats(x['inference_ms'] for x in samples if not x['generates_chunk']),
                               host_pipeline=stats(x['host_pipeline_ms'] for x in samples),
                               prepared_model_subset=stats(x['prepared_model_ms'] for x in samples if x.get('prepared_model_ms') is not None)))
    if sampler:
        result['memory'] = dict(context_only=context, loaded=loaded, warmed=warmed, final=sampler.sample(),
            sampled_peak_device_total_bytes=sampler.peak_gpu, sampled_peak_host_RSS_bytes=sampler.peak_rss,
            process_lifetime_peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(), sample_interval_ms=10,
            external_JAX_memory_included_in_device_total=True)
    write(root/'standalone/profiles'/f'{mode}-{name}-r{rep}.json', result)


def actor(root, name, config, endpoint, output, reference):
    import types
    from native_baselines import backend
    sys.path.insert(0, str(ROOT/'baseline/evaluation/new-data-20261025/scripts'))
    import policy_transport
    import evaluate_noisy64
    policy_transport.RemotePolicy = lambda address, contract: backend(root, name, 64)
    protocol_path = ROOT/'baseline/evaluation/new-data-20261025/data-protocol.json'
    p = read(root/'active-protocol.json')
    before = environment()
    args = types.SimpleNamespace(config=config, endpoint=endpoint, output=output, reference=reference,
                                 timeout_seconds=7200, policy_tcp='127.0.0.1:0', data_protocol=protocol_path)
    result = evaluate_noisy64.evaluate(args, read(protocol_path), dict(checkpoint_sha256=p['packages'][name]['sha256']))
    metrics_path = output/'evaluation/evaluation_metrics.json'
    metrics = read(metrics_path)
    write(output/'evaluation/evaluation_metrics.native.json', metrics)
    metrics.update(environment_before=before, environment_after=environment(),
                   hardware_scope='Directly recorded in actor, simulator shares GPU during SR; not standalone latency',
                   cohort_summary=dict(all_calls=stats(metrics['cohort_policy_call_ms']),
                                       steady=stats(metrics['cohort_policy_call_ms'][1:]),
                                       first=stats(metrics['cohort_policy_call_ms'][:1])),
                   first_summary=stats(x['inference_ms'] for x in metrics['samples'] if x['episode_first']),
                   steady_summary=stats(x['inference_ms'] for x in metrics['samples'] if not x['episode_first']))
    write(metrics_path, metrics)
    result.update(policy_transport='Local qualified native package; no network service',
                  SR_scope='Previously inspected paired development1215030000/1; no fitting/checkpoint selection',
                  model_microbatch=1, cohort_contexts_served_sequentially=64,
                  supporting_cohort_time_not_divided_by64=True)
    write(output/'report.json', result)
    write(output/'evaluation/report.json', result)


def case(root, name, group):
    from qawm_assembly.mini_training import prepare_config
    from qawm_assembly.mini_modal_cold_compare import native_study
    from qawm_assembly.mini_modal_evaluation import local_runtime
    from guard_mini_owned_children_20261020 import register_tree, clean
    from resume_mini_frozen_selectors_20261024 import RendererFatalFilter
    import psutil
    protocol = read(root/'active-protocol.json')
    place = native_study(root/'SR'/str(group))/'cases'/name
    place.mkdir(parents=True, exist_ok=False)
    prepare_config(root/'inputs'/f'evaluation-{group}.yaml', place, collect_only=True)
    runtime = local_runtime(place)
    endpoint = ROOT/'runs/sockets'/f'all-native-baselines-{os.getpid()}.sock'
    output = root/'SR'/str(group)/name
    reference = Path(protocol['reset_references'][str(group)])
    owned = {}
    server = worker = None
    offset = 0

    def monitor():
        nonlocal offset
        stop_check(root, protocol)
        for pid, ct in list(owned.items()):
            register_tree(pid, ct, owned)
        with (place/'server.log').open() as f:
            f.seek(offset)
            text = f.read()
            offset = f.tell()
        if RendererFatalFilter().search(text):
            raise RuntimeError('Simulator fatal log: '+text[-5000:])

    try:
        with (place/'server.log').open('x') as sl, (place/'worker.log').open('x') as wl:
            command = ['bash', str(ROOT/'Mini/reset_repair_train_server_20261022.sh'),
                       '--config', str(place/'config.yaml'), '--endpoint', str(endpoint),
                       '--status', str(place/'server-status.json'), '--runtime-root', str(runtime)]
            server = subprocess.Popen(command, cwd=ROOT, stdout=sl, stderr=subprocess.STDOUT, start_new_session=True)
            owned[server.pid] = psutil.Process(server.pid).create_time()
            startup_deadline = time.time()+900
            while read(place/'server-status.json').get('phase') != 'serving':
                monitor()
                if server.poll() is not None:
                    raise RuntimeError('Simulator exited before serving')
                if time.time() > startup_deadline:
                    raise TimeoutError('Simulator startup deadline')
                state(root, 'starting_simulator', model=name, group=group, native_directory=str(place))
                time.sleep(2)
            command = [sys.executable, '-u', str(SELF), '--root', str(root), '--actor', name,
                       str(place/'config.yaml'), str(endpoint), str(output), str(reference)]
            worker = subprocess.Popen(command, cwd=ROOT, stdout=wl, stderr=subprocess.STDOUT, start_new_session=True)
            owned[worker.pid] = psutil.Process(worker.pid).create_time()
            write(place/'processes.json', dict(server_pid=server.pid, server_create_time=owned[server.pid],
                  worker_pid=worker.pid, worker_create_time=owned[worker.pid]))
            deadline = time.time()+7500
            while worker.poll() is None:
                monitor()
                if server.poll() is not None and read(output/'status.json').get('phase') != 'complete':
                    raise RuntimeError('Simulator ended before admitted result')
                if time.time() > deadline:
                    raise TimeoutError('Native cohort deadline')
                progress = read(output/'evaluation/progress.json')
                state(root, 'evaluating', model=name, group=group, decision=progress.get('decision',0))
                time.sleep(2)
            if worker.returncode:
                raise RuntimeError('Native package actor failed: '+str(place/'worker.log'))
            server.wait(timeout=120)
            monitor()
            if server.returncode or read(place/'server-status.json').get('phase') != 'closed':
                raise RuntimeError('Simulator did not close cleanly')
            result = read(output/'report.json')
            metrics = read(output/'evaluation/evaluation_metrics.json')
            assert result['episodes'] == 64 and result['weights_processors_unchanged'] and metrics['complete']
            assert len(metrics['samples']) == 6400 and len(metrics['cohort_policy_call_ms']) == 100
            expected = 64*math.ceil(100/protocol['packages'][name]['execution_length'])
            assert sum(x['generates_chunk'] for x in metrics['samples']) == expected
            write(root/'case-records'/f'{group}-{name}.json', dict(
                package=name, group=group, episodes=64, successes=result['counts']['old_detector_success'],
                report=str(output/'report.json'), metrics=str(output/'evaluation/evaluation_metrics.json'),
                native_artifacts=str(place), stationary_socket_passed=True, effective_input_audit_passed=True,
                checkpoint=protocol['packages'][name], new_training_updates=0))
    except BaseException:
        write(root/'failures'/f'cohort-{group}-{name}.json', dict(error=traceback.format_exc(),
                                                               native_artifacts=str(place), SR_admitted=False))
        raise
    finally:
        for pid, ct in list(owned.items()):
            register_tree(pid, ct, owned)
        clean(owned)
        if endpoint.exists():
            endpoint.unlink()


def worker(root, protocol, label, args, *, GPU=True):
    import psutil
    from guard_mini_owned_children_20261020 import register_tree, clean
    owned = {}
    deadline = min(protocol['deadline_epoch'], time.time()+protocol['worker_timeout_seconds'])
    while True:
        stop_check(root, protocol)
        snapshot = gpu()
        if snapshot['idle']:
            time.sleep(1)
            if gpu()['idle']:
                break
        if time.time() > deadline-60:
            raise TimeoutError('GPU did not return idle after owned previous worker')
        state(root, 'waiting_for_GPU_idle', stage=label, GPU=snapshot)
        time.sleep(5)
    verify(protocol)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='0' if GPU else '', JAX_PLATFORMS='cuda' if GPU else 'cpu',
               HDF5_USE_FILE_LOCKING='FALSE',
               XLA_PYTHON_CLIENT_PREALLOCATE='false', XLA_PYTHON_CLIENT_MEM_FRACTION='.65',
               PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               PYTHONPATH=str(ROOT/'src')+os.pathsep+str(ROOT/'scripts')+os.pathsep+str(root/'runtime'),
               OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', NUMBA_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    try:
        with (root/'logs'/f'{label}.log').open('x') as log:
            child = subprocess.Popen([sys.executable, '-u', str(SELF), '--root', str(root), *args],
                                     cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            owned[child.pid] = psutil.Process(child.pid).create_time()
            event(root, dict(kind='worker_start', stage=label, pid=child.pid, create_time=owned[child.pid],
                             GPU_preflight=snapshot, exclusive_lease=str(LEASE), GPU_worker=GPU))
            while child.poll() is None:
                register_tree(child.pid, owned[child.pid], owned)
                stop_check(root, protocol)
                if time.time() > deadline-60:
                    raise TimeoutError('Bounded worker stage deadline: '+label)
                time.sleep(3)
            event(root, dict(kind='worker_end', stage=label, pid=child.pid, exit_code=child.returncode))
            verify(protocol)
            if child.returncode:
                raise RuntimeError(f'{label} failed; see {root / "logs" / (label+".log")}')
    finally:
        for pid, ct in list(owned.items()):
            register_tree(pid, ct, owned)
        clean(owned)


def try_admission(root, protocol, lease):
    pending = pending_dependencies(protocol)
    snapshot = gpu()
    locked = admitted = False
    try:
        if not pending:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX|fcntl.LOCK_NB)
                locked = True
                if snapshot['idle']:
                    time.sleep(5)
                    admitted = gpu()['idle'] and not pending_dependencies(protocol)
                    if admitted:
                        verify(protocol)
                        stop_check(root, protocol, queued=True)
            except BlockingIOError:
                pass
        return admitted, pending, snapshot
    except BaseException:
        admitted = False
        raise
    finally:
        if locked and not admitted:
            fcntl.flock(lease, fcntl.LOCK_UN)


def coordinate(root):
    protocol = read(root/'protocol.json')
    queued = time.time()
    def interrupt(signum, frame):
        raise KeyboardInterrupt('Owned queue stopped')
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    try:
        with LEASE.open('a+') as lease:
            while True:
                try:
                    stop_check(root, protocol, queued=True)
                    admitted, pending, snapshot = try_admission(root, protocol, lease)
                except OSError as error:
                    if error.errno not in RETRYABLE_IO:
                        raise
                    io_event(root, 'queued admission', error)
                    state(root, 'waiting_for_shared_filesystem', automatic_restart=False,
                          message='Waiter remains alive; no GPU worker may start before checks recover')
                    time.sleep(20)
                    continue
                if admitted:
                    break
                state(root, 'queued_after_current_PPO_and_GPU', pending_dependencies=pending,
                      GPU=snapshot, waiting_seconds=time.time()-queued)
                time.sleep(20)
            verify(protocol)
            protocol['deadline_epoch'] = time.time()+protocol['maximum_active_seconds']
            write(root/'active-protocol.json', protocol)
            write(root/'GPU-admission.json', dict(admitted_local=now(), pid=os.getpid(), GPU_preflight=gpu(),
                  pending_dependencies=[], lease=str(LEASE), deadline_epoch=protocol['deadline_epoch']))
            state(root, 'verifying_package_readback_after_GPU_admission')
            worker(root, protocol, 'package-integrity', ['--integrity'], GPU=False)
            failures = []
            for name in protocol['package_order']:
                stop_check(root, protocol)
                try:
                    state(root, 'qualifying_native_input_output', model=name)
                    worker(root, protocol, 'qualification-'+name, ['--qualification', name])
                    assert read(root/'preparation'/f'qualification-{name}.json')['passed']
                    for mode in ['latency', 'memory']:
                        for rep in (range(3) if mode == 'latency' else range(1)):
                            state(root, 'isolated_profile', model=name, mode=mode, repetition=rep)
                            worker(root, protocol, f'{mode}-{name}-r{rep}', ['--profile', name, str(rep), mode])
                    for group in protocol['groups']:
                        state(root, 'queued_SR_cohort', model=name, group=group)
                        worker(root, protocol, f'SR-{group}-{name}', ['--case', name, str(group)])
                    write(root/'package-status'/f'{name}.json', dict(phase='complete', finished_local=now()))
                except (KeyboardInterrupt, TimeoutError):
                    raise
                except Exception:
                    failures.append(name)
                    write(root/'package-status'/f'{name}.json', dict(phase='failed_qualification_or_evaluation',
                          error=traceback.format_exc(), finished_local=now(), automatic_retry=False))
                    # Preserve the failed attempt; other independent packages still run.
                    verify(protocol)
                safe_publish(root)
            state(root, 'complete_with_package_failures' if failures else 'complete',
                  failed_packages=failures, new_training_updates=0)
    except KeyboardInterrupt:
        state(root, 'paused_by_user', automatic_restart=False)
        raise
    except BaseException:
        state(root, 'needs_attention', error=traceback.format_exc(), automatic_restart=False)
        raise
    finally:
        safe_publish(root)


def summaries(root):
    protocol = read(root/'protocol.json')
    models = {}
    resources = {}
    for name, descriptor in protocol['packages'].items():
        records = [read(root/'case-records'/f'{g}-{name}.json') for g in protocol['groups']]
        records = [r for r in records if r]
        count = sum(r['episodes'] for r in records)
        success = sum(r['successes'] for r in records)
        models[name] = dict(checkpoint=descriptor, complete=count == 128,
                            completed_episodes=count, successes=success if count else None,
                            SR_percent=success/128*100 if count == 128 else None,
                            cohorts=records, status=read(root/'package-status'/f'{name}.json'),
                            qualification=read(root/'preparation'/f'qualification-{name}.json'))
        timings = [read(root/'standalone/profiles'/f'latency-{name}-r{i}.json') for i in range(3)]
        memory = read(root/'standalone/profiles'/f'memory-{name}-r0.json')
        if all(timings) and memory:
            samples = [s for t in timings for s in t['samples']]
            resources[name] = dict(
                steady=stats(s['inference_ms'] for s in samples if not s['episode_first']),
                all_calls=stats(s['inference_ms'] for s in samples),
                episode_first=stats(s['inference_ms'] for s in samples if s['episode_first']),
                chunk_generation=stats(s['inference_ms'] for s in samples if s['generates_chunk']),
                native_action_queue=stats(s['inference_ms'] for s in samples if not s['generates_chunk']),
                host_pipeline=stats(s['host_pipeline_ms'] for s in samples),
                prepared_model_subset=stats(s['prepared_model_ms'] for s in samples if s.get('prepared_model_ms') is not None),
                load_ms=[t['load_ms'] for t in timings], cold_call_ms=[t['cold_call_ms'] for t in timings],
                parameters=timings[0]['parameters'], memory=memory['memory'],
                inference_scope=timings[0]['inference_scope'],
                strict_prepared_GPU_full_policy_comparable=timings[0]['strict_prepared_GPU_full_policy_comparable'])
    return models, resources


def publish(root):
    # Before GPU admission no samples exist; avoid importing numpy/Torch in waiter.
    protocol = read(root/'protocol.json')
    if (root/'standalone/profiles').exists() and any((root/'standalone/profiles').glob('*.json')):
        models, resources = summaries(root)
    else:
        p = read(root/'protocol.json')
        models = {n:dict(checkpoint=d, complete=False, completed_episodes=0, successes=None, SR_percent=None,
                         status=read(root/'package-status'/f'{n}.json')) for n,d in p['packages'].items()}
        resources = {}
    complete = all(m['complete'] for m in models.values())
    families = {}
    for kind in ['best', 'latest']:
        names = [f'ACT_seed{seed}_{kind}' for seed in range(3)]
        if not all(name in models for name in names):
            continue
        rows = [models[name] for name in names]
        if all(row['complete'] for row in rows):
            import statistics
            rates = [row['SR_percent'] for row in rows]
            families['ACT_'+kind] = dict(fitting_seeds=[0,1,2],
                seed_successes=[row['successes'] for row in rows], seed_SR_percent=rates,
                mean_SR_percent=sum(rates)/3, sample_SD_percentage_points=statistics.stdev(rates),
                episodes_per_fitting_seed=128, shared_reset_groups=True)
    write(root/'comparison-report.json', dict(overall_complete=complete, requested_packages=len(models),
          evaluated_packages=sum(m['complete'] for m in models.values()),
          completed_episodes=sum(m['completed_episodes'] for m in models.values()),
          SR_scope='Inspected development1215030000/1;128 episodes/package', models=models,
          fitting_seed_families=families, no_test_based_checkpoint_selection=True, new_training_updates=0))
    if resources:
        write(root/'resource-summary.json', resources)
    status = read(root/'status.json')
    lines = ['# All packaged baseline evaluation; Smol execution length1', '',
             f'Updated {now()} (Asia/Shanghai). Phase **{status.get("phase")}**.', '',
             f'Run: `{root}`. {sum(m["complete"] for m in models.values())}/{len(models)} checkpoints complete; '
             f'{sum(m["completed_episodes"] for m in models.values())}/{128*len(models)} SR episodes.', '',
             'Required predecessor campaigns must satisfy their completion gates and exit before this queue acquires '
             'the canonical exclusive GPU lease and passes idle preflight. No preemption, shared-source edit, '
             'training update or restart of previous studies. Large checkpoint readback and all GPU work wait for admission.', '',
             'Manual controls: `envs/wam/bin/python scripts/queue_mini_all_completed_baselines_20261026.py --start` '
             'starts a new frozen run when free or queues when busy; `--pause` stops only packaged baselines; '
             '`--check` reads current state. Paused/failed runs and their logs stay preserved. '
             'The current launcher stores local control state and retries transient shared-filesystem errors. '
             '[Start/pause details](BASELINE_EVALUATION_START_PAUSE_20261026.md).', '',
             'Predecessors: '+('; '.join(d['root']+(' (successful parent and child audits required)' if d.get('require_success') else '')
                                        for d in protocol.get('dependencies', [])) or 'none pending at preparation')+'.', '',
             '| Package | Predicted horizon | Execute before prediction | Completed episodes | SR | Prediction mean, ms |',
             '|---|---:|---:|---:|---:|---:|']
    for name, m in models.items():
        d = m['checkpoint']
        sr = f'{m["successes"]}/128 ({m["SR_percent"]:.2f}%)' if m['complete'] else 'pending'
        latency = f'{resources[name]["chunk_generation"]["mean_ms"]:.3f}' if name in resources else 'pending'
        lines.append(f'|{name}|{d["predicted_horizon"]}|{d["execution_length"]}|{m["completed_episodes"]}|{sr}|{latency}|')
    for family, row in families.items():
        lines += ['', f'{family}: seed0/1/2 SR={row["seed_SR_percent"]}; mean={row["mean_SR_percent"]:.2f}%, '
                  f'sample SD={row["sample_SD_percentage_points"]:.2f} percentage points.']
    lines += ['', 'ACT executes one temporally aggregated action per prediction using native older-query-first '
              'history,100 predicted queries. Smol keeps its trained50-action generation horizon but executes only '
              'the first action,then reobserves. pi0/pi0.5 retain native50/10 execution lengths. '
              'DP uses EMA FP32 weights, a16-step diffusion trajectory, two observation steps, '
              'an8-action execution queue and100 DDPM steps. Its selected EMA validation-best snapshot '
              'is step91515 from a run paused at189131/1000000 planned updates. '
              'All consume RGB plus the trained14 joint/estimated-socket values, versus42 for the WAM reference.', '',
              '128 SR episodes/checkpoint:two paired64-clone inspected development groups1215030000/1,100 executed '
              'actions,120Hz physics/10Hz simulated control,original task-detector SR,stationary socket. '
              'No success-based stop/hold or coded task controller. Native input/action parity and independent '
              'context history/RNG qualification precede every checkpoint’s SR.', '',
              'Three fresh batch1 timing workers and one separate memory worker/checkpoint;16 training replay '
              'episodes×100 calls/process,10 native prediction warmups. Raw mean/p50/p95/p99,first/steady/cold/load, '
              'true prediction/queue reuse,logical/Torch/JAX counts and peak memory are saved. '
              'Smol primary timing is prepared-GPU full policy. ACT/OpenPI/DP primary is their complete native host '
              'pipeline,including CPU normalization/tokenization/aggregation and transfers; prepared-model GPU '
              'subsets are separate and never called full-policy timing. These latency boundaries must remain '
              'explicit when comparing with WAM. SR cohort timings are supporting and never divided by64.', '',
              'One frozen package per family:Smol validation-best8k, ACT seed0 validation-best epoch160, '
              'DP EMA validation-best91515. Seed0 was fixed by convention,not ranked by outcomes; '
              'report each successes/128 and SR,without across-seed means or SD. '
              'pi0/pi0.5 are final30k snapshots,not validation-selected best. Existing Smol execute50 results remain preserved.', '',
              'Queued maximum48h; admitted maximum24h; one bounded attempt/stage,one package/worker at a time. '
              'A failed package is preserved and the next independent package may proceed. '
              'No automatic restart after user stop or frozen-source/contract change.', '',
              f'[Frozen protocol]({root/"protocol.json"}) · [Comparison data]({root/"comparison-report.json"}).', '']
    for parent in [ROOT/'Mini/doc', ROOT/'Mini/new_data']:
        path = parent/'ALL_BASELINE_PACKAGE_EVALUATION_20261026.md'
        atomic_text(path, '\n'.join(lines))


def watch(root):
    import psutil
    from guard_mini_owned_children_20261020 import register_tree, clean
    protocol = read(root/'protocol.json')
    owned = {}
    def interrupt(signum, frame):
        raise KeyboardInterrupt('Owned watchdog stopped')
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    try:
        with (root/'logs/coordinator.log').open('x') as log:
            child = subprocess.Popen([sys.executable, '-u', str(SELF), '--root', str(root), '--coordinate'],
                                     cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            owned[child.pid] = psutil.Process(child.pid).create_time()
            write(root/'processes.json', dict(watchdog_pid=os.getpid(),
                  watchdog_create_time=psutil.Process().create_time(), coordinator_pid=child.pid,
                  coordinator_create_time=owned[child.pid]))
            while child.poll() is None:
                for pid, ct in list(owned.items()):
                    register_tree(pid, ct, owned)
                active = read(control_root(root)/'active-protocol.json')
                hard = active.get('deadline_epoch', protocol['queue_deadline_epoch'])
                if time.time() > hard:
                    raise TimeoutError('Owned watchdog hard deadline')
                try:
                    if stop_requested(root):
                        raise KeyboardInterrupt('User stop-request')
                except OSError as error:
                    if error.errno not in RETRYABLE_IO:
                        raise
                    io_event(root, 'watchdog shared stop check', error)
                try:
                    safe_publish(root)
                except Exception:
                    write(root/'reporter-error.json', dict(error=traceback.format_exc(), local=now()))
                time.sleep(20)
        write(root/'watchdog-status.json', dict(phase=read(root/'status.json').get('phase'),
              coordinator_exit_code=child.returncode, finished_local=now(), automatic_restart=False))
    except KeyboardInterrupt:
        state(root, 'paused_by_user', automatic_restart=False)
        write(root/'watchdog-status.json', dict(phase='paused_by_user', automatic_restart=False))
        raise
    except BaseException:
        state(root, 'needs_attention', error=traceback.format_exc(), automatic_restart=False)
        write(root/'watchdog-status.json', dict(phase='failed', automatic_restart=False))
        raise
    finally:
        for pid, ct in list(owned.items()):
            register_tree(pid, ct, owned)
        clean(owned)
        safe_publish(root)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--start', action='store_true', help='GPU busy:queue; GPU free:start after safety checks. Creates one new frozen run.')
    ap.add_argument('--pause', action='store_true', help='Pause only the current packaged-baseline queue and its owned workers')
    ap.add_argument('--check', action='store_true', help='Show current GPU/queue state without starting any worker')
    ap.add_argument('--prepare-and-queue', action='store_true')
    ap.add_argument('--prepare-paused', action='store_true', help='Freeze the selected five-package plan without launching any worker')
    ap.add_argument('--after-run', type=Path, action='append', default=[],
                    help='Wait for successful predecessor parent/child audits and process exit; repeatable')
    ap.add_argument('--root', type=Path)
    for flag in ['watchdog', 'coordinate', 'integrity']:
        ap.add_argument('--'+flag, action='store_true')
    ap.add_argument('--qualification')
    ap.add_argument('--profile', nargs=3)
    ap.add_argument('--case', nargs=2)
    ap.add_argument('--actor', nargs=5)
    args = ap.parse_args()
    if sum(map(bool, [args.start, args.prepare_and_queue, args.prepare_paused, args.pause, args.check])) > 1:
        ap.error('Choose one action: --start, --pause, --check, --prepare-and-queue or --prepare-paused')
    if args.after_run and not (args.start or args.prepare_and_queue or args.prepare_paused):
        ap.error('--after-run requires --start, --prepare-and-queue or --prepare-paused')
    sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
    if args.prepare_paused:
        print(json.dumps(prepare(args.after_run, paused=True), indent=2))
        return
    if args.start or args.prepare_and_queue:
        print(json.dumps(start_request(args.after_run), indent=2))
        return
    if args.pause:
        print(json.dumps(pause_current(), indent=2))
        return
    if args.check:
        pointer = read(ROOT/'Mini/new_data/current-all-baseline-evaluation.json')
        snapshot = gpu()
        print(json.dumps(dict(GPU=snapshot, current_queue=pointer,
              phase=read(Path(pointer['root'])/'status.json').get('phase') if pointer else None,
              action_if_start_requested='Start when GPU lease and idle checks pass' if snapshot['idle'] else 'Queue until GPU lease and idle checks pass',
              worker_started=False), indent=2))
        return
    if args.root is None:
        ap.error('--root is required for an existing frozen run')
    root = args.root.absolute()
    sys.path.insert(0, str(root/'runtime'))
    if args.watchdog:
        watch(root)
    elif args.coordinate:
        coordinate(root)
    elif args.integrity:
        integrity(root)
    elif args.qualification:
        qualification(root, args.qualification)
    elif args.profile:
        profile(root, args.profile[0], int(args.profile[1]), args.profile[2])
    elif args.case:
        case(root, args.case[0], int(args.case[1]))
    elif args.actor:
        actor(root, args.actor[0], *map(Path, args.actor[1:]))
    else:
        ap.error('Select a queue or worker operation')


if __name__ == '__main__':
    main()
