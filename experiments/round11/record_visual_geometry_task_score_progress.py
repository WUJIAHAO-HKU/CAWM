"""Record executed changes separately from formal results and prepared work."""
from pathlib import Path
import datetime,json,shlex,subprocess,sys
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
subprocess.run([sys.executable,str(HERE/'record_priority_h10_pipeline_v1.py')],check=True)
v=json.loads((HERE/'ROUND11_LATEST.json').read_text(encoding='utf-8'));a=v['A100'];n=v['native']
pipeline=json.loads((HERE/'MATCHED_VISUAL_GEOMETRY_PIPELINE_ACTIVATED.json').read_text(encoding='utf-8'))
value=dict(schema='qawm-actual-visual-geometry-task-score-progress-v1',
    recorded_at=datetime.datetime.now().astimezone().isoformat(),
    formal_training_counts={name:x['actual_committed_updates'] for name,x in a['training'].items()},
    actual_v18_backend_unchanged=True,formal_QAT_updates=a['formal_QAT_updates_by_recipe'],QAT_owner=a['QAT_owner'],
    QAT_matched_observation_and_score_owner=pipeline['QAT'],
    remaining_A1_A3_training_queue=a['remaining_ablation_queue'],
    old30_public_RGB_progress=n['contact_reference_v30_public_progress'],
    old30_interrupted_development_receipt=n['contact_reference_v30_development_cutoff'],
    old31_interrupted_development_receipt=n['visual_task_score_v31_development_cutoff'],
    original_contact_QA_native31=n['visual_task_score_v31_full_rate_QA'],
    current_RGB_constraint_replay=n['support_consistent_RGB_replay'],
    current_native32_owner=n['support_consistent_RGB_v32_owner'],current_native32=n['support_consistent_RGB_v32_status'],
    current_native32_executor=n['support_consistent_RGB_v32_executor_agreement'],
    current_native32_static_properties=n['support_consistent_RGB_v32_static_properties'],
    current_native32_full_rate_QA=n['support_consistent_RGB_v32_full_rate_QA'],
    full_teacher_native_handoff=pipeline['native'],
    native_development_checkpoint_actual_updates=dict(grounding=5000,H1=100,H5=100,H10=0),
    full_neural_parameters=1098888,only_declared_RGB_robot_and_geometric_priors_used=True,
    private_diagnostic_contact_frames_never_training_labels=True,Task2_formal_SR=None,
    Task2_complete_pick_place_release_success_not_yet_established=True,
    next=['Let the active native32 full300-control development protocol reach its actual endpoint or terminal failure; do not restart for optional profiling',
          'Continue actual frozen M0/A2 updates and actual-completion A1/A3 training handoffs',
          'Run matched ordinary/contact FP16/W8A8 QAT only from the actual full M0; every recipe retains300 updates and effectiveB4',
          'Use completed-teacher v14 numerical calibration with the matched RGB geometry before its native trial',
          'Wire separately trained variant inference, then freeze and execute independent matched test protocols; no partial-weight or inspected-development result is formal SR'])
raw=json.dumps(value,indent=2)+'\n'
(HERE/'VISUAL_GEOMETRY_TASK_SCORE_MAINLINE_PROGRESS.json').write_text(raw,encoding='utf-8')
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    doc='/opt/data/private/qawm_assembly/Mini/doc'
    with s.open(doc+'/experiment_20261102_visual_geometry_and_task_score.json','w') as f:f.write(raw)
    heading='### 2 November 2026: diagnose actual retreat, constrain impossible RGB geometry and align full-teacher/QAT task scoring'
    note=(heading+'\n\n'
        'A CPU replay of25 completed public RGB/proprioception frames from native30 found estimated tool-object distance increasing88.06to219.11um while the estimated object position moved little. All25 observation geometry/velocity gates remained valid. '
        'This establishes a planning-progress problem, not a causal proof that only the learned reward is wrong. The native30 development prefix was deliberately interrupted after43 completed controls; its unfinished control, source and raw traces are preserved and excluded from formal SR. '
        'Native31 retains the same H5-complete full1098888-parameter weights and H5/K16/I1 MPPI, learned discounted reward and full physical transition. It adds an explicit terminal score using predicted object-goal distance, mean finger gaps, lift height and near-goal separation. No scripted trajectory/action generator or simulator truth enters scoring. '
        'Its first reference/accelerated MPPI action agreed exactly. Actual native31 contact-positive audit coverage was593 physics frames, each using the original live reference. These are isolated diagnostics, never593 RGB training labels. Capture/reference summaries agreed on these frames after the recorder fix. '
        'A separate13-frame current-RGB replay showed estimated cube centres2.3to2.9um below the orientation-independent declared-support bound. The new measurement filter raises an impossible centre only when the whole known cube lies within the known support footprint and both corrected projections stay within the original3px limit with positive depth. '
        'All13 corrections were accepted, with the original geometry/velocity flags unchanged; representative residuals were about1.85/1.11px. The filter changes the constrained estimate before the ordinary measurement-time velocity calculation, not contact labels or learned confidence. It does not establish true3D accuracy or task success. '
        'Native31 was then retained as an interrupted development prefix when this diagnosed measurement amendment was introduced. Its original run and cutoff receipt remain intact. '
        'Native32 uses this RGB geometry amendment and the same explicit task score, full learned model, native4kHz physics, all400 QA ticks per control and300-control task endpoint. Static SDK joint limits and local centres of mass are cached and compared again at every control boundary; dynamic poses/velocities/contacts/forces are not cached and the servo/adhesion arithmetic is retained. '
        'Static-property reuse has not established an end-to-end speed improvement. Early measured simulation/capture times remain about13s per control; near-contact planning can still require fine-solver retries and miss the100ms deadline. '
        'The actual full-teacher v14 watcher and QAT ownerv7 now carry the same current-RGB support constraint and terminal task-score definition. Source construction was checked against actual existing policy, driver and numerical-calibration templates without changing checkpoint counters or launching fake complete teachers. '
        'QAT uses both FP16/W8A8 profiles, ordinary/contact recipes, effectiveB4 and300 actual paired updates per recipe. Its new source has not executed a formal QAT optimizer update; it still waits for actual5000/100/100/100 M0 completion. The completed-teacher numerical calibration retains fixed TRAIN windows and the original fine solver fallback, with the matched support-consistent neural geometry and pixel-space goal fit. '
        'Both A100 float-training processes and the A1/A3 handoff queue continue unchanged on the v18 backend. Actual current counters are '+json.dumps(value['formal_training_counts'])+'. '
        'No complete pick/place/release success or formal Task2 SR has yet been established. Native32 should now run to its real endpoint or terminal failure, rather than be interrupted for optional speed profiling. See the companion JSON for actual process/counter/source evidence and remaining formal work.\n')
    code="from pathlib import Path;p=Path(%r);h=%r;t=%r;old=p.read_text();p.open('a').write(('\\n'+t) if h not in old else '');print('journal_updated')"%(doc+'/past_experiment.md',heading,note)
    print(execute(c,'python3 -c '+shlex.quote(code)).strip())
finally:s.close();c.close()
print(json.dumps(dict(counts=value['formal_training_counts'],native32=value['current_native32'],
    QAT_owner_pid=pipeline['QAT']['pid'],full_teacher_watcher_pid=pipeline['native']['pid'],formal_Task2_SR=None)))
