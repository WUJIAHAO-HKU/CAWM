"""Record actual current evidence, preserving unsuccessful development runs."""
from pathlib import Path
import datetime,json,shlex
from transfer_public_targets import connection,read
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly';R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    code=r'''from pathlib import Path
import json,statistics
R=Path(%r);D=R/'intermediate-M0-H5-complete-native-v26-feasible-MPPI'
read=lambda p:json.loads(p.read_text()) if p.exists() else None
rows=[json.loads(x) for x in (D/'seed202610902/public-policy-calls.jsonl').read_text().splitlines()]
times=[r['record']['timing']['policy_ms']/1000 for r in rows if not r.get('failed') and r['index']>0]
backs=[dict(index=r['index'],alpha=r['record']['planner']['feasibility_backtracking']['accepted_factor'])
 for r in rows if not r.get('failed') and r['record']['planner'].get('feasibility_backtracking')]
replay=read(R/'native-v26-visual-replay-v2/RESULT.json')
v=dict(v26_status=read(D/'seed202610902/status.json'),successful_policy_calls=len(times)+1,
 successful_nonfirst_policy_seconds=dict(min=min(times),median=statistics.median(times),max=max(times)),
 actual_backtracking_recoveries=backs,geometry_replay=dict(frames=replay['frames'],fresh_valid_frames=replay['fresh_valid_frames']),
 observability_motion_proof=read(R/'visual-observability-MPPI-v1/CAMERA_MOTION_PROOF.json'),
 v27_owner=read(R/'intermediate-M0-H5-complete-native-v27-observable-MPPI/OWNER.json'),
 v27_status=read(R/'intermediate-M0-H5-complete-native-v27-observable-MPPI/seed202610902/status.json'),
 fusion_owner=read(R/'resolved-accuracy-core-fusion-v2/OWNER.json'),fusion_admission=read(R/'resolved-accuracy-core-fusion-v2/ADMISSION.json'))
print(json.dumps(v))
'''%R
    value=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
    value.update(recorded_local=datetime.datetime.now().astimezone().isoformat(),formal_Task2_success_rate=None,
        architecture_parameters=1098888,simulator_pose_or_contact_training_labels_added=False,
        current_native_weights=dict(grounding=5000,H1=100,H5=100,H10=0),full_teacher_used=False)
    queue=HERE/'SELECTED_ADJOINT_ADOPTION_QUEUE.json'
    value['conditional_adjoint_adoption']=json.loads(queue.read_text(encoding='utf-8')) if queue.exists() else None
    raw=json.dumps(value,indent=2)
    (HERE/'V26_OBSERVABILITY_AND_ADJOINT_PROGRESS.json').write_text(raw,encoding='utf-8')
    with s.open(P+'/Mini/doc/experiment_20261102_observability_and_selected_adjoint.json','w') as f:f.write(raw+'\n')
    heading='### 2 November 2026: preserve the36-control failure; camera-observability planning and selected-adjoint continuation'
    note=(heading+'\n\n'
        'The full H5-completion checkpoint, with5000 grounding,100 H1,100 H5 and0 H10 updates, executed36 native development controls and stopped on actual visual geometry failure. '
        'The object remained visible in the global image but left the moving wrist image. No complete grasp/place/release success or formal SR was obtained. '
        'Successful nonfirst policy timings and actually exercised backtracking factors are recorded in the companion JSON; they are simulator-side engineering timings, not the standalone paper latency. '
        'A read-only replay retained35 fresh-valid geometry measurements over37 public RGB frames with all original stereo/visibility gates. '
        'The initial replay script had a variable-name typo and exited; its files were preserved and a separately versioned CPU replay repaired that typo without training. '
        'A camera motion predictor based exclusively on permitted robot kinematics and calibrated camera poses matched36 adjacent public records within1.45nm translation and1.23e-6 rotation-matrix error. '
        'The queued full-model development revision additionally requires the predicted object corners to remain within both image boundaries with an8pixel margin. This does not predict occlusion and does not change physical validity flags. '
        'A separate fresh-process whole-contact-kernel fusion check uses physical-unit numerical criteria frozen before execution. It retains all40 original contact iterations and primitive guards, and preserves the earlier normalized-action rejection. '
        'CPU selected-normal-adjoint checks passed30 complete-forward/VJP cases including real model-generated contact packets and boundary ties. The original exhaustive forward search is unchanged. '
        'A full B4/H10 gradient/update check waits for the active M0 block to exit naturally; only its scheduler is temporarily paused. An automatic conditional handoff is queued after actual qualification, with M0/A2 workers uninterrupted and dependent QAT/ablation/teacher-watcher bindings updated together. '
        'Formal update counters remain actual checkpoint counts. QAT still waits for a genuinely completed M0 teacher. All previous failed attempts and scientific splits are retained.\n')
    code="from pathlib import Path;p=Path(%r);h=%r;t=%r;old=p.read_text();p.open('a').write(('\\n'+t) if h not in old else '');print('journal_retained_and_updated')"%(P+'/Mini/doc/past_experiment.md',heading,note)
    print(execute(c,'python3 -c '+shlex.quote(code)).strip())
    print(json.dumps({k:value[k] for k in ['successful_nonfirst_policy_seconds','actual_backtracking_recoveries','geometry_replay','v27_owner','v27_status']}))
finally:s.close();c.close()
