"""Persist actual mainline work and the failed recorder's preserved evidence."""
from pathlib import Path
import datetime,json,shlex,subprocess,sys
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
subprocess.run([sys.executable,str(HERE/'record_priority_h10_pipeline_v1.py')],check=True)
latest=json.loads((HERE/'ROUND11_LATEST.json').read_text(encoding='utf-8'))
a=latest['A100'];n=latest['native']
deployment=json.loads((HERE/'COMPLETED_TEACHER_WATCHER_V13_DEPLOY.json').read_text(encoding='utf-8'))
admission=json.loads((HERE/'COMPLETED_NATIVE_IMPLEMENTATION_V13_ADMISSION.json').read_text(encoding='utf-8'))
value=dict(schema='qawm-contact-reference-mainline-progress-v1',
    recorded_at=datetime.datetime.now().astimezone().isoformat(),
    actual_training={k:v['actual_committed_updates'] for k,v in a['training'].items()},
    actual_backend='canonical-v18; neither rejected fused core nor unhelpful selected-adjoint candidate adopted',
    QAT_owner=a['QAT_owner'],formal_QAT_updates=a['formal_QAT_updates_by_recipe'],
    actual_A1_A3_queue=a['remaining_ablation_queue'],
    native30_owner=n['contact_reference_v30_owner'],native30_status=n['contact_reference_v30_status'],
    native30_full_rate_QA=n['contact_reference_v30_full_rate_QA'],
    failed29_status=n['buffered_QA_v29_status'],
    failed29_raw_contact_capture_error_preserved=n['contact_reference_v30_previous_failure'],
    completed_teacher_handoff=deployment,completed_teacher_current_status=latest['native_full_teacher_watcher'],
    source_construction_only_not_full_teacher_execution=admission['source_construction_check'],
    handoff_contact_evidence_at_freeze=dict(
        actual_reference_contact_frames=admission['authoritative_original_contact_reference_frames'],
        actual_contact_execution_observed=admission['actual_contact_reference_execution_observed'],
        captured_contact_equivalence_claimed=False),
    architecture_parameters=1098888,actual_development_checkpoint_updates=dict(grounding=5000,H1=100,H5=100,H10=0),
    actual_complete_teacher_required=dict(grounding=5000,H1=100,H5=100,H10=100),
    actual_complete_teacher_specific_train_only_numerical_calibration_required=True,
    physical_simulation_rate_Hz=4000,all400_control_physics_ticks_retained=True,
    simulator_truth_inputs_or_training_labels_added=False,
    Task2_formal_SR=None,full_pick_place_release_success_not_yet_established=True,
    next=['Allow the existing full300-control native development attempt to reach its actual endpoint or terminal failure',
          'Continue unchanged full M0/A2 training, actual-completion QAT and A1/A3 handoff',
          'Run actual complete-teacher numerical calibration before its native development and independent matched evaluation',
          'Do not promote partial-weight trials, operator checks, missing positives or source-construction checks to task results'])
raw=json.dumps(value,indent=2)+'\n'
(HERE/'CONTACT_REFERENCE_HANDOFF_MAINLINE_PROGRESS.json').write_text(raw,encoding='utf-8')
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    P='/opt/data/private/qawm_assembly/Mini/doc'
    with s.open(P+'/experiment_20261102_original_contact_reference_mainline.json','w') as f:f.write(raw)
    heading='### 2 November 2026: preserve the failed contact capture and restore original contact-frame QA in the full-teacher handoff'
    note=(heading+'\n\n'
        'The v29 buffered-recorder attempt completed six controls, then stopped during control7 at physics tick2537. Actual state, CAD gap, support and mesh comparisons agreed; reconstructed native contact summaries differed. '
        'The failed run, raw private tensors and mismatch receipt remain unchanged; the reconstructed contact-force fields are not qualified as equivalent. '
        'The v30 attempt uses the same actual H5-complete full1098888-parameter model and unchanged H5/K16/I1 MPPI, native4kHz physics,300-control protocol and original task endpoint. '
        'Its recorder clones native contact views before requesting friction views. Every contact-positive physics tick calls the original live geometry/contact snapshot and retains that original result as authoritative. '
        'No-contact frames retain the buffered geometry implementation and live reference checks; all400 actual physics ticks remain recorded. Capture/reference disagreements are preserved, not overridden as equal. '
        'The completed-teacher v13 handoff now carries this recorder, the already measured RGB tracker, declared camera/robot-domain feasibility, AR1 proposals and re-evaluated MPPI backtracking. It replaces only the idle local v12 watcher; active GPU training and native trial are not interrupted. '
        'The handoff still requires actual5000/100/100/100 optimizer updates, the frozen source/data/recipe and v18 backend, worker exit and a model-specific TRAIN-only predictor-resolution calibration. No partial checkpoint counter or qualification flag is changed. '
        'At source-freeze time, actual contact-reference execution coverage was '+str(admission['authoritative_original_contact_reference_frames'])+' frames; empty contact coverage is not presented as a contact-equivalence test. Later observed native contacts remain separate run evidence. '
        'Actual current training counters are '+json.dumps(value['actual_training'])+'. Formal QAT updates are '+json.dumps(value['formal_QAT_updates'])+'. '
        'The QAT owner already binds both FP16/W8A8 profiles and ordinary/contact recipes to the actual completed M0 and the same expanded H10 data/backend. It does not wait for direct positive labels to appear before starting. '
        'No new simulator truth input or training target was added. No full Task2 success or formal success rate has yet been established. The companion JSON records source-construction scope, process statuses, all preserved failures and actual counters.\n')
    code="from pathlib import Path;p=Path(%r);h=%r;t=%r;old=p.read_text();p.open('a').write(('\\n'+t) if h not in old else '');print('journal_updated')"%(P+'/past_experiment.md',heading,note)
    print(execute(c,'python3 -c '+shlex.quote(code)).strip())
finally:s.close();c.close()
print(json.dumps(dict(counts=value['actual_training'],native_controls=value['native30_status']['executed_controls'],
    QAT=value['formal_QAT_updates'],complete_teacher_watcher_pid=deployment['pid'],formal_Task2_SR=None)))
