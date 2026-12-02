"""Preserve measured grasp root causes, with every counterfactual segregated."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118)
try:
 code=r'''from pathlib import Path
import json,time
G=Path(__G__);S=G.parent/'fixed10-matched-evaluation-v3-measurement-tolerance';P=Path('/opt/data/private/qawm_assembly')
read=lambda p:json.loads(Path(p).read_text())
trace=read(G/'SINGLE_TRAIN_TRACE.json');relaxed=read(G/'TOLERANCE20_TRAIN_TRACE.json');cf=read(G/'RGB_FIT_PHYSICS_CF.json');first=read(G/'FIRST_GRASP_REJECTION.json')
assert read(G/'RGB_FIT_PHYSICS_CF_STATUS.json')['phase']=='complete'
assert read(G/'FIRST_GRASP_REJECTION_STATUS.json')['phase']=='complete'
state=read(S/'EVALUATION_STATUS.json');job=S/'jobs'/state['job'];seed=str(state['seed']);out=job/('seed'+seed)
private=out/'native'/seed;paths=sorted(private.glob('private-control-*.json'))
paths=[p for p in paths if not p.name.endswith('-failed.json')]
task_progress=None
if paths and (private/'private-initial-diagnostic.json').exists():
 initial=read(private/'private-initial-diagnostic.json');rows=[read(p) for p in paths]
 task_progress=dict(scope='Offline evaluation diagnostics only, never policy input',actual_controls=len(rows),
  peak_vertical_displacement_um=max(r['object_position_m'][2]-initial['object_position_m'][2] for r in rows)*1e6,
  last_finger_contacts=rows[-1].get('finger_contact_counts'),last_object_position_m=rows[-1]['object_position_m'])
v=dict(schema='qawm-grasp-stage-actual-root-findings-v6',epoch=time.time(),
 scope='TRAIN-only diagnostics and separately identified native development execution; no formal SR',
 episode=202611030002,checkpoint=trace['checkpoint'],new_collection_episodes=0,neural_architecture_simplified=False,
 demonstrated_action_alignment={k:x for k,x in trace['action_alignment'].items() if k not in ['recorded_actions','commanded_apertures_m']},
 default_observer=dict(total_frames=len(trace['frames']),first_missing_object_frame=next(r['frame'] for r in trace['frames'] if not r['fresh'][0][0]),
   invalid_frames=[r['frame'] for r in trace['frames'] if not all(r['geometry_valid'][0])],
   full_vs_four_frame_position_differences_um=[dict(frame=r['frame'],difference_um=r['position_difference_um']) for r in trace['history_comparison']]),
 relaxed_observer_probe=dict(estimated_pose_tolerance_m=20e-6,not_deployed=True,all29fresh=all(r['fresh'][0][0] for r in relaxed['frames']),
   all29valid=all(all(r['geometry_valid'][0]) for r in relaxed['frames']),teacher_lift_hold_open=relaxed['predictions']),
 singleton_probe=dict(note='B1 results differ from the three-row bank: singleton teacher lift is accepted but predicts a fall. Do not generalize the B3 rejection to every execution shape.',tests=first['tests']),
 RGB_target_counterfactual=dict(note='Fitting existing image-space weak labels is a target reconstruction, not an independent pose-accuracy measurement. This fitted pose never enters a policy or native episode.',
   CAD_gaps_m=cf['CAD_gaps_m'],state_comparison=cf['state_comparison'],tests=cf['tests']),
 current_native_owner={k:x for k,x in state.items() if k not in ['results','attempt']},offline_native_progress=task_progress,
 next_decision='Repair the initial estimated contact pose / bounded actuator-position projection interface, then verify demonstrated lift prediction before treating extra training or more MPPI samples as the solution.',
 existing_A100_main_and_A2_training_unchanged=True,formal_task2_SR=None)
dest=G/'GRASP_ROOT_FINDINGS_V6.json';dest.write_text(json.dumps(v,indent=2))
doc=P/'Mini/doc';(doc/'grasp_stage_root_findings_v6_20261102.json').write_text(json.dumps(v,indent=2))
with (doc/'past_experiment.md').open('a') as f:
 f.write('\n\n### 2026-11-02: Successful TRAIN grasp replay isolates observer and initial-contact projection failures\n\n'
  'A causal replay of complete successful TRAIN episode202611030002with frozen full M0-H10checkpoint705162c0excludes action-label timing/units: command translation residual is3.28e-10mmaximum, aperture7.28e-12mand previous action exactly matches. With the v6observer and10umestimated-CAD tolerance, object measurements first disappear at frame14and confidence becomes invalid at17-20. Replacing only the observer tolerance with a separately named20umTRAIN probe preserves all29fresh/valid observations. That relaxed profile is not deployed and does not establish grasp success.\n\n'
  'On the same demonstrated lift state, the three-row teacher/hold/open bank rejects lift and hold and accepts opening. A separate singleton execution with the same full model accepts the demonstrated lift at both10msand0.5mspredictor resolutions but predicts a fall of roughly16um. Thus the bank rejection cannot be generalized to B1: execution-shape dependence remains in the underlying contact computation beyond the previously repaired adaptive coarse/fine selection. All exact outputs and invalid flags are preserved.\n\n'
  'The target reconstruction probe fits only the existing TRAIN RGBsilhouette corner targets, not simulator states. The inferred pose has about1-1.6umnegative finger gaps versus9-10umfor the neural pose. Even with this better RGB-derived pose, the strict bounded position projection moves the object about484umhorizontally before the first velocity solve; the one-control prediction falls roughly368umand remains marked feasible. Both physics-only and complete hybrid exhibit this behavior. The tiny target reconstruction residual is algebraic consistency with existing weak targets, not independently measured pose accuracy. No fitted state is fed to an actual policy.\n\n'
  'This isolates the initial estimated-contact / actuator-position projection interface as a major grasp-stage blocker, in addition to neural orientation error and observer rejection. More candidates or more epochs alone do not resolve that behavior. The same ten TRAIN trajectories, full network, ongoing A100M0/A2runs and protected final seeds are preserved. The v6native development owner continues; complete learned grasp/place success and formal SRremain unestablished.\n')
print(json.dumps(dict(record=str(dest),current_native_owner=v['current_native_owner'],offline_native_progress=task_progress,formal_SR=None)))
'''.replace('__G__',repr(G))
 v=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=20))
 s=c.open_sftp();s.get(G+'/GRASP_ROOT_FINDINGS_V6.json',str(H/'GRASP_ROOT_FINDINGS_V6.json'));s.close()
 (H/'GRASP_ROOT_FINDINGS_RECORD.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:c.close()
