"""Write the current source-backed mainline facts and preserved failures."""
from pathlib import Path
import datetime,json,shlex,subprocess,sys
from transfer_public_targets import connection
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
subprocess.run([sys.executable,str(HERE/'record_priority_h10_pipeline_v1.py')],check=True)
latest=json.loads((HERE/'ROUND11_LATEST.json').read_text(encoding='utf-8'))
a=latest['A100'];n=latest['native']
value=dict(schema='qawm-known-command-domain-and-full-rate-buffering-progress-v1',
    recorded_at=datetime.datetime.now().astimezone().isoformat(),
    formal_training_counts={role:v['actual_committed_updates'] for role,v in a['training'].items()},
    formal_QAT_updates=a['formal_QAT_updates_by_recipe'],
    full_B4_H10_adjoint_numerical_check=a['selected_normal_adjoint_full_B4_admission'],
    selected_adjoint_not_adopted_performance=a['selected_normal_adjoint_performance_decision'],
    actual_training_backend='canonical-v18; no selected-adjoint or rejected fused core deployed',
    native_failure27=n['observable_v27_status'],known_domain_regression=n['known_robot_domain_failure_regression'],
    native28=n['robot_domain_v28_status'],native29_owner=n['buffered_QA_v29_owner'],
    native29=n['buffered_QA_v29_status'],native29_advance=n['buffered_QA_v29_advance'],
    actual_buffered_native_shadow=n['buffered_QA_v29_live_shadow'],
    all800_geometry_qualification=n['buffered_all800_tick_geometry_admission'],
    actual_A2_native_factory=n['actual_A2_native_restore'],physics_baseline_separation=n['physics_baseline_separation'],
    fused_core_not_adopted=n['resolved_accuracy_fusion_admission'],
    Task2_formal_success_rate=None,Task2_full_grasp_place_release_success_not_yet_observed=True,
    native_development_checkpoint_updates=dict(grounding=5000,H1=100,H5=100,H10=0),
    actual_neural_architecture_parameters=1098888,simulator_truth_inputs_or_training_labels_added=False,
    new_private_full_rate_buffers_never_training_authorized=True,
    next=['Finish the active full300-control native development protocol or preserve its actual terminal failure',
        'Continue true M0/A2 training and completion-bound QAT on the unchanged v18 backend',
        'Carry the measured known robot domain/current-RGB observer into the actual complete-teacher development handoff before independent testing',
        'Qualify native capture/contact reconstruction when real finger contacts first occur; all400 ticks remain retained',
        'Complete named variant native planning and independent matched evaluations; restoration alone is not a baseline result'])
raw=json.dumps(value,indent=2)
(HERE/'ROBOT_DOMAIN_BUFFERED_MAINLINE_PROGRESS.json').write_text(raw,encoding='utf-8')
P='/opt/data/private/qawm_assembly';c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    with s.open(P+'/Mini/doc/experiment_20261102_robot_domain_and_buffered_full_rate_QA.json','w') as f:f.write(raw+'\n')
    heading='### 2 November 2026: repair robot command-domain failures and buffer every full-rate QA state'
    note=(heading+'\n\n'
        'The v27 full-model development attempt executed21 controls and stopped on the sensor audit. The wrist mount position/rotation still matched calibration; the arm had diverged after the command first left the already declared acquisition domain. '
        'At control20, the arm tracking error was0.0712um. At control21, the commanded opening was48.6061um (declared minimum50.508729um) and command height379.8872um (declared minimum380.7772um); tracking error reached4502um. '
        'The next planner rejects candidate and returned sequences outside these fixed public robot command bounds, with20nm numerical guard. It also keeps predicted object corners in both calibrated images. Executed actions are never projected or replaced by a scripted grasp controller. '
        'The full1098888-parameter model, native4kHz physics,300-control maximum protocol and original physical constraints remain present. v28 passed a27-control repaired prefix, then received an explicit owned resource cutoff so the full protocol could restart with buffered full-rate QA. That prefix is not a completed task trial or formal SR. '
        'CPU/BLAS thread settings are1. The isolated CPU geometry profiler measured about2.84x improvement; this is not whole-policy or whole-control latency. '
        'All800 original geometry audits from two retained real simulation controls (including the unstable failure) matched original mesh/safety decisions. CAD gaps differed by at most1.74e-18m and support gaps by2.40e-18m, within the existing1e-10m numerical execution tolerance. Original safety thresholds are unchanged. '
        'The live buffered implementation retains every400 per-control actual GPU state/contact-buffer sample, transfers batches, applies all independent original mesh checks, and retains raw private tensors. It also compares reference live snapshots before reporting QA. No raw diagnostic tensor becomes a model observation or training target. '
        'The original scalar/batched comparisons with overly strict floating support-gap equality were preserved. The final comparison uses the same1e-10m bound for CAD and support arithmetic and requires identical original safety classifications at all800 ticks. '
        'The selected normal adjoint passed the complete B4/H10 forward-loss,18 gradient-group and isolated parameter-update comparison on the actual17-update M0 checkpoint. Both QA optimizer steps are engineering-only. Full GPU costs did not establish a speed improvement (reference179.46s forward+178.23s backward; candidate181.26s+186.62s, including first-signature checks), so no v19 backend or dependent-owner replacement was adopted. '
        'The earlier handoff precheck encountered a missing transient status field; official counters remained in the checkpoint. Its error was preserved, and future checks now read checkpoint counters. The maintenance gate was released and unchanged v18 M0/A2 training continues. QAT still waits for actual full M0 completion. '
        'Separately trained A2-H5 weights were restored as the actual988136-parameter pooled relation model and passed dual-RGB observation gates. The B1 physics-only predictor produced bitwise-identical two-step physical states after learned event/contact-head perturbation, with no residual callback. Neither check is a completed Task2 baseline evaluation. '
        'No full pick/place/release success or formal QAT result has yet been claimed. See the companion JSON for actual checkpoint counters, process statuses, all qualification/failure records and remaining work.\n')
    code="from pathlib import Path;p=Path(%r);h=%r;t=%r;old=p.read_text();p.open('a').write(('\\n'+t) if h not in old else '');print('journal_updated')"%(P+'/Mini/doc/past_experiment.md',heading,note)
    print(execute(c,'python3 -c '+shlex.quote(code)).strip())
    print(json.dumps(dict(counts=value['formal_training_counts'],native29=value['native29'],
        buffered_live_shadow=value['actual_buffered_native_shadow'],formal_SR=None)))
finally:s.close();c.close()
