"""Reconcile real workers and immutable receipts after the H1 milestone."""
from pathlib import Path
import json
import shlex
import time

from transfer_public_targets import connection, read

HERE = Path(__file__).resolve().parent
T = '/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference'
R = '/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'


def optional(sftp, path):
    try:
        return read(sftp, path)
    except IOError:
        return None


def worker(sftp, status):
    pid = (status or {}).get('pid', (status or {}).get('PID'))
    if not pid:
        return dict(pid=None, live=False)
    try:
        with sftp.open('/proc/%d/cmdline' % pid, 'rb') as stream:
            cmd = stream.read().replace(b'\0', b' ').decode(errors='replace')
        own = ('qawm-contact' in cmd or 'qawm_assembly' in cmd)
        return dict(pid=pid, live=own, own_command=cmd[:1600] if own else None)
    except IOError:
        return dict(pid=pid, live=False)


def brief(status):
    return {k: (status or {}).get(k) for k in ('phase', 'pid', 'PID', 'phase_updates',
        'actual_optimizer_updates_this_block', 'actual_motion_updates_this_block',
        'complete', 'elapsed_s', 'error', 'executed_controls', 'success', 'outcome')}


def committed_counts(client):
    # A resumed block need not have published its first update yet. Read the
    # actual atomically saved checkpoint, rather than treating a missing
    # per-block counter as zero total training updates.
    code = """import hashlib,io,json,time,torch
from pathlib import Path
root=Path('/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference')
result={}
for role in ['M0','A2']:
    raw=(root/'runs'/role/'seed0/H5/checkpoint.pt').read_bytes()
    payload=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    result[role]=dict(checkpoint_sha256=hashlib.sha256(raw).hexdigest(),phase_updates=payload['resume']['phase_updates'],optimizer_steps=int(payload['state_dict']['optimizer_steps']),world_optimizer_steps=int(payload['state_dict']['world_optimizer_steps']),verified_epoch=time.time())
print(json.dumps(result))
"""
    _, out, err = client.exec_command("env CUDA_VISIBLE_DEVICES='' /opt/qawm-contact/envs/train/bin/python -c "+shlex.quote(code), timeout=30)
    text = out.read().decode()
    error = err.read().decode()
    if out.channel.recv_exit_status():
        raise RuntimeError('Cannot reconcile committed checkpoint counters: '+error[-1000:])
    return json.loads(text)


a = d = None
try:
    a = connection('10.103.9.37', 50791)
    d = connection('219.223.181.7', 25118)
    s = a.open_sftp()
    t = d.open_sftp()
    record = dict(epoch=time.time(), scope='Ongoing full-model development and fixed training recipe',
        goal_status='active', formal_results_complete=False, architecture_preserved=True,
        checkpoint_receipt=read(s, '/opt/qawm-contact/round11/H1-complete-native-replay-v18/VERIFICATION.json'),
        CPU_native_replay=read(s, '/opt/qawm-contact/round11/H1-complete-native-replay-v18/REPORT.json'),
        training={}, formal_SR=None)
    for role, stage in [('M0', 'H5'), ('A2', 'H5')]:
        status = optional(s, T+'/runs/'+role+'/seed0/'+stage+'/status.json')
        record['training'][role] = dict(stage=stage, status=brief(status), worker=worker(s, status),
            owner=optional(s, T+'/operations/'+role+'-owner-status.json'))
    record['QAT'] = optional(s, T+'/operations/QAT-owner-status.json')
    record['committed_checkpoints'] = committed_counts(a)
    for role in ['M0', 'A2']:
        record['training'][role]['committed_checkpoint'] = record['committed_checkpoints'][role]
        owner_phase = (record['training'][role]['owner'] or {}).get('phase', '')
        if owner_phase == 'waiting_owned_between_block_projection_preflight':
            record['training'][role]['current_execution_phase'] = 'controlled_wait_for_full_model_GPU_preflight_then_resume_checkpoint'
    record['native_development'] = dict(
        previous_v17_status=optional(t, R+'/intermediate-M0-native-v17/seed202610901/status.json'),
        previous_v17_perception=optional(t, R+'/intermediate-M0-native-v17/native-perception-replay/REPORT.json'),
        current_v18_status=optional(t, R+'/intermediate-M0-native-v18/seed202610901/status.json'),
        current_v18_owner=optional(t, R+'/intermediate-M0-native-v18/OWNER.json'),
        current_v18_ready=optional(t, R+'/intermediate-M0-native-v18/READY.json'),
        current_v18_agreement=optional(t, R+'/intermediate-M0-native-v18/FIRST_EXECUTOR_AGREEMENT.json'))
    record['native_development']['worker'] = worker(t, record['native_development']['current_v18_status'])
    v19 = R+'/intermediate-M0-native-v19-exact-projection'
    ready19 = optional(t, v19+'/READY.json')
    if ready19 is not None:
        status19 = optional(t, v19+'/seed202610901/status.json')
        record['native_development'].update(current_version='v19-exact-projection',
            current_root=v19, current_v19_ready=ready19,
            current_v19_status=status19, current_v19_owner=optional(t, v19+'/OWNER.json'),
            current_v19_agreement=optional(t, v19+'/FIRST_EXECUTOR_AGREEMENT.json'),
            worker=worker(t, status19))
        handoff = optional(t, v19+'/CONTROLLED_RESOURCE_HANDOFF.json')
        if handoff is not None:
            record['native_development'].update(controlled_resource_handoff=handoff,
                current_execution_phase='intermediate_development_interrupted_for_new_TRAIN_data',
                completed_native_episode=False, formal_SR=None)
    replay_root = '/opt/qawm-contact/round11/development-native-v19-replay-v1'
    replay = optional(s, replay_root+'/status.json')
    record['parallel_public_development_replay'] = dict(root=replay_root, status=replay,
        worker=worker(s, replay), inputs=optional(s, replay_root+'/INPUT_BINDINGS.json'),
        current_frame_RGB_fits_are_scoring_references_only=True)
    record['temporal_proposal_development'] = optional(s,
        '/opt/qawm-contact/round11/temporal-mppi-proposal-v1/NUMERICAL_PROPOSAL_CHECKS.json')
    if (HERE/'RELEASE_RGB_TRANSFER_STATUS.json').exists():
        record['new_public_RGB_transfer'] = json.loads((HERE/'RELEASE_RGB_TRANSFER_STATUS.json').read_text(encoding='utf-8'))
    record['normal_projection_graph_candidate'] = optional(t,
        R+'/normal-projection-graph-candidate-v4/gpu-check/REPORT.json')
    record['normal_projection_actual_route'] = dict(
        CPU_v5=optional(t, R+'/normal-projection-graph-candidate-v5/CPU-INTEGRATION.json'),
        GPU_full_model_queue=optional(s, '/opt/qawm-contact/round11/normal-projection-full-joint-v5/QUEUE_STATUS.json'),
        GPU_queue_handoff=optional(s, '/opt/qawm-contact/round11/normal-projection-full-joint-v5/HANDOFF.json'),
        current_native_normal_graph_active=False,
        current_native_observed_normal_graph_calls=0,
        note='v19 reference/raw-executor MPPI equality is valid; v19 normal graph factory alias was not active. CPU v5 fixes the copied globals and imported aliases; full GPU/gradient verification is queued, not complete.')
    v7_root = '/opt/qawm-contact/round11/normal-projection-full-joint-v7'
    v7 = optional(s, v7_root+'/QUEUE_STATUS.json')
    if v7 is not None:
        record['normal_projection_actual_route'].update(
            latest_GPU_full_model_root=v7_root,
            GPU_full_model_queue=v7,
            latest_candidate=optional(s, v7_root+'/candidate/status.json'),
            latest_candidate_worker=worker(s, optional(s, v7_root+'/candidate/status.json')),
            original_complete_reference=optional(s, '/opt/qawm-contact/round11/normal-projection-full-joint-v6/reference/status.json'),
            codegen_context_check=optional(s, v7_root+'/source/CODEGEN_CONTEXT_CHECK.json'),
            comparison=optional(s, v7_root+'/COMPARISON.json'),
            note='v7 corrects raw-function compilation context with import torch; strict code guard retained; all4 FP32/FP64 raw/history source guards passed. Original complete B4/H10 update is reused byte-for-byte; active candidate GPU forward/backward must still finish.')
    record['RGB_contact_loss_numerical_fix'] = optional(s,
        '/opt/qawm-contact/round11/stable-RGB-contact-likelihood-v1/STABLE_ATTACHMENT_CHECKS.json')
    record['user_native_resource_priority'] = optional(t,
        R+'/operations/RESOURCE_PRIORITY_USER_20261101.json')
    record['competing_native_task_stop'] = optional(t,
        R+'/operations/USER_PRIORITY_PREEMPTION_20261101.json')
    record['new_RGB_release_TRAIN_cohort'] = dict(
        protocol=optional(t, R+'/contact-wide-aperture-train-v1/COLLECTION_PROTOCOL.json'),
        deployment=optional(t, R+'/contact-wide-aperture-train-v1/DEPLOY_RECEIPT.json'),
        coordinator=optional(t, R+'/contact-wide-aperture-train-v1/COORDINATOR.json'),
        merged_into_current_training_dataset=False)
    record['data_limitations'] = dict(
        successful_grasp_release_demonstrations_available=False,
        development_geometry='50um cube,350um support,150um nominal same-support relocation; user adopted this geometry for the paper on2026-11-01',
        inspected_development_frames_never_training_authorized=True)
    data = json.dumps(record, indent=2)
    (HERE/'H1_COMPLETE_NATIVE_V18_PROGRESS.json').write_text(data, encoding='utf-8')
    journal = '/opt/data/private/qawm_assembly/Mini/doc/experiment_20261101_H1_complete_native_retry_v18.json'
    with t.open(journal, 'w') as stream:
        stream.write(data)
    marker = '##2026-11-01 H1 complete and unchanged-model native retry v18'
    log = '/opt/data/private/qawm_assembly/Mini/doc/past_experiment.md'
    with t.open(log) as stream:
        existing = stream.read().decode()
    if marker not in existing:
        with t.open(log, 'a') as stream:
            stream.write('\n\n'+marker+'\n\n'
                'M0 completed5000 grounding and100 full-B4 H1 optimizer updates; '
                'all18 learned groups have recorded nonzero gradients and changed tensors. '
                'The owner automatically entered H5 while A2 continues H5. Formal QAT still '
                'waits for the complete H1/H5/H10 teacher. H1 checkpoint SHA256 '
                'a33600858276a8115fa02cf41f4d34c1e952d9ac60df3934a123874d5335872a.\n\n'
                'The H1=79 native attempt v17 initialized Isaac but executed zero controls: '
                'goal-plane reprojection3.035px failed the unchanged3px visual gate. '
                'At the fixed H1=100 milestone, CPU replay of the same inspected development '
                'frame passes object/goal geometry and initial declared-stationary velocity; '
                'goal worst reprojection2.951px. No source, geometry gate, camera, task endpoint '
                'or neural module changed. The separate v18 H5/K16/I1 native development '
                'attempt has been launched with the milestone checkpoint. Its first actual '
                'reference/accelerated MPPI comparison must pass before any action. '
                'There is no Task2 success or complete-teacher QAT result yet. This development '
                'geometry is50um/350um and is not the pending80um/200um paper protocol. '
                'Inspected development frames are excluded from training. '
                'Actual status is in experiment_20261101_H1_complete_native_retry_v18.json.\n')
    latest_path = HERE/'ROUND11_LATEST.json'
    latest = json.loads(latest_path.read_text(encoding='utf-8'))
    latest.update(updated_epoch=record['epoch'], goal_status='active',
        current_goal_turn_classification='progress', formal_results_complete=False,
        full_H1_milestone=record['checkpoint_receipt'], training=record['training'],
        committed_checkpoints=record['committed_checkpoints'],
        QAT=record['QAT'], native_development=record['native_development'],
        normal_projection_graph_candidate=record['normal_projection_graph_candidate'],
        normal_projection_actual_route=record['normal_projection_actual_route'],
        new_RGB_release_TRAIN_cohort=record['new_RGB_release_TRAIN_cohort'],
        parallel_public_development_replay=record['parallel_public_development_replay'],
        temporal_proposal_development=record['temporal_proposal_development'],
        RGB_contact_loss_numerical_fix=record['RGB_contact_loss_numerical_fix'],
        user_native_resource_priority=record['user_native_resource_priority'],
        competing_native_task_stop=record['competing_native_task_stop'],
        new_public_RGB_transfer=record.get('new_public_RGB_transfer'),
        latest_actual_native_controls=(record['native_development'].get('current_v19_status') or {}).get('executed_controls'),
        next_required_actions=[
            'Let the current M0 training block finish, then execute the exclusive queued reference/candidate full B4/H10 gradient and optimizer check; resume unchanged v16 training afterwards',
            'Do not admit active normal projection graphs for native execution until real positive GPU-call receipts and full matched MPPI agreement exist',
            'Collect the separate 12-seed,32-control RGB wide-aperture TRAIN cohort under the shared native lease; preserve current frozen matched training data and all failed attempts',
            'The H1-only v19 developer trial was deliberately interrupted at23 controls for TRAIN collection; preserve it as incomplete, do not interpret stale running status or supervisor returncode0 as completed success',
            'Read the full-model CPU development replay against RGB-fitted future references; no future image enters imagined belief and this inspected episode remains excluded from training/final test',
            'Stage new public RGB shards directly between hosts with transfer_release_rgb_v1.py; require a fresh data census and matched-recipe amendment before training on them',
            'AR1 MPPI proposal and covariance correction passed CPU numerical checks only; keep it separate until same-budget development calibration, with all physics/returned-mean checks retained',
            'Finish the actual v7 GPU1 normal-graph B4/H10 candidate update and compare every gradient/parameter to the completed v6 reference; A2 resumes from its exact checkpoint afterwards',
            'The RGB any-finger likelihood has a reproduced probability-clamp zero-gradient bug; stable log-space replacement is implemented and CPU-verified but not applied to frozen runs. Admit a matched M0/A2 phase correction and verify a full actual joint update',
            'New wide-aperture seed1901 supplied9 safe transitions and0 weak co-motion positives before retained QA failure; seed1902 has passed more thanH10-length controls. Inspect actual fitted labels and add predeclared random contact-motion excitation if positive evidence remains sparse',
            'The user authorized preempting competing jobs on the donor RTX4090; initial blocking24-env job was stopped and native collection now owns the GPU. Preserve scoped authorization and exact-PID checks',
            'Continue M0/A2 H5/H10 and the complete-teacher automatic ordinary/contact QAT owner',
            'Keep adopted Task2 geometry50um cube/350um support/150um same-support relocation; quantitative paper cells remain pending until independently measured'],
        data_limitations=record['data_limitations'])
    latest_path.write_text(json.dumps(latest, indent=2), encoding='utf-8')
    print(json.dumps(dict(M0=record['training']['M0']['status'], A2=record['training']['A2']['status'],
        QAT=record['QAT'], native_status=record['native_development'].get('current_v19_status', record['native_development']['current_v18_status']),
        native_worker=record['native_development']['worker']), indent=2))
finally:
    if a:
        a.close()
    if d:
        d.close()
