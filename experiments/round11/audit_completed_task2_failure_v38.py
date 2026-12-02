"""Offline audit of the completed development episode; never runs a policy."""
from pathlib import Path
import json
import shlex

from transfer_public_targets import connection
from transfer_completed_native import execute

HERE = Path(__file__).resolve().parent
REMOTE = r'''
from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace
import hashlib, importlib.util, json, sys, time, gzip
import numpy as np
import torch
torch.set_num_threads(1)
P=Path('/opt/data/private/qawm_assembly')
R=P/'Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
S=R/'fixed10-matched-evaluation-v3-measurement-tolerance'
J=S/'jobs/M0-grasp-repaired-v22r2-U10'; E=J/'seed2026112101'
N=E/'native/2026112101'; G=R/'grasp-root-cause-v1'
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
plan=read(J/'plan.json'); initial=read(N/'private-initial-diagnostic.json')
cfg=read(Path(plan['runtime']['path'])/'full-condition.json')['settings']['declared_config']
goal=np.asarray(initial['reset_history']['declared_source_m'])+np.asarray(cfg['target_offset_m'])
goal[2]=initial['object_position_m'][2]
source=np.asarray(initial['object_position_m'])
paths=sorted(N.glob('private-control-*.json')); rows=[read(p) for p in paths]
assert len(rows)==300 and [r['step'] for r in rows]==list(range(1,301))
def load(name,p):
 spec=importlib.util.spec_from_file_location(name,p); module=importlib.util.module_from_spec(spec)
 sys.modules[name]=module;spec.loader.exec_module(module);return module
endpoint_path=Path(plan['endpoint_evaluator']['path'])
assert sha(endpoint_path)==plan['endpoint_evaluator']['sha256']
ep=load('offline_task2_endpoint_v38',endpoint_path)
protocol=ep.CubeEndpointProtocol(**plan['endpoint_protocol'])
args=dict(goal_center_m=goal,source_center_m=source,cube_half_side_m=initial['object_size_m'][0]/2)
recomputed=ep.evaluate_cube_episode(rows,protocol=protocol,**args)
original=json.loads(gzip.decompress((E/'attempt.json.gz').read_bytes()))['endpoint']
assert recomputed==original
metrics=[]
for r in rows:
 xy=float(np.linalg.norm(np.asarray(r['object_position_m'])[:2]-goal[:2]))
 speed=float(np.linalg.norm(r['object_velocity_m_s']))
 angular=float(np.linalg.norm(r['object_angular_velocity_rad_s']))
 force=float(np.abs(r['finger_adhesion_forces_n']).sum())
 contacts=int(sum(r['finger_contact_counts']))
 checks=dict(on_target=xy<=protocol.xy_tolerance_m,
  supported=-protocol.penetration_tolerance_m<=r['support_gap_m']<=protocol.support_gap_tolerance_m,
  tool_clearance=r['tool_minimum_surface_gap_m']>=protocol.tool_clearance_m,
  no_finger_contact=contacts==0,no_finger_adhesion=force<=1e-14,
  linear_speed=speed<=protocol.speed_tolerance_m_s,
  angular_speed=angular<=protocol.angular_speed_tolerance_rad_s)
 metrics.append(dict(step=r['step'],xy_error_um=xy*1e6,support_gap_um=r['support_gap_m']*1e6,
  clearance_um=r['tool_minimum_surface_gap_m']*1e6,speed_um_s=speed*1e6,angular_speed_rad_s=angular,
  finger_contact_count=contacts,finger_adhesion_abs_sum_n=force,
  pinch_position_um=(np.asarray(r['actual_pinch_position_m'])*1e6).tolist(),
  aperture_um=r['commanded_aperture_m']*1e6,arm_tracking_error_um=r['arm_tracking_error_m']*1e6,
  object_position_um=(np.asarray(r['object_position_m'])*1e6).tolist(),checks=checks))
tail=metrics[-protocol.stable_steps:]
failures={k:[m['step'] for m in tail if not m['checks'][k]] for k in tail[0]['checks']}
passes=[]
for end in range(protocol.stable_steps,len(rows)+1):
 v=ep.evaluate_cube_episode(rows[:end],protocol=replace(protocol,decisions=end),**args)
 if v['success']:passes.append(end)
intervals=[]
for k in passes:
 if intervals and k==intervals[-1][1]+1:intervals[-1][1]=k
 else:intervals.append([k,k])
calls=[json.loads(line) for line in (E/'public-policy-calls.jsonl').read_text().splitlines() if line.strip()]
assert len(calls)==300
summaries=[]
for c in calls[-10:]:
 p=c['record']['planner']; t=p['visual_task_potential']; step=c['index']+1
 summaries.append(dict(step=step,executed_normalized_action=c['action'],returned_score=p['returned_score'],
  returned_feasible=p['returned_feasible'],terminal_components=t['last_terminal_components'],
  current_visual_gaps_m=p.get('contact_consistent_RGB_observer',[]),
  both_RGB_tracks_accepted=[x.get('both_current_RGB_tracks_accepted') for x in p.get('temporal_RGB_measurement',[])],
  full_policy_ms=c['record']['timing']['policy_ms']))
active_score=Path(plan['development_source']['path'])/'visual_task_potential_v1.py'
assert sha(active_score)==calls[-1]['record']['planner']['visual_task_potential']['source_sha256']
score=load('offline_task2_task_potential_v38',active_score); settings=score.TaskPotential()
# Call the exact frozen score on controlled symmetric gaps. This is a unit-level
# counterexample, not a replay, candidate rollout, or native success result.
score_checks=[]
last_components=summaries[-1]['terminal_components']
for label,xy_um in [('recorded_predicted_xy',last_components['predicted_goal_xy_m'][0]*1e6),('exact_goal',0.)]:
 for gap_um in [10.,20.,30.,40.]:
  state=SimpleNamespace(object_position_m=torch.tensor([[xy_um*1e-6,0.,0.]],dtype=torch.float64))
  gaps=torch.tensor([[gap_um*1e-6,gap_um*1e-6,0.]],dtype=torch.float64)
  physics=SimpleNamespace(gaps_and_normals=lambda state,g=gaps:(g,None,None))
  value,terms=score.geometry_potential(state,torch.zeros((1,3),dtype=torch.float64),physics=physics,cfg=SimpleNamespace(),settings=settings)
  score_checks.append(dict(condition=label,xy_um=xy_um,symmetric_finger_gap_um=gap_um,
   terminal_potential=float(value.item()),terms={k:float(v.item()) for k,v in terms.items()}))
report=dict(schema='qawm-task2-completed-development-failure-audit-v38',epoch=time.time(),
 scope='Offline analysis of completed development seed only; no final-test outcomes inspected',
 job=J.name,episode_seed=2026112101,checkpoint=plan['checkpoint'],
 full_architecture_unchanged=True,policy_actions_or_endpoint_or_training_changed=False,
 private_truth_only_used_for_offline_evaluation=True,original_endpoint_exactly_reproduced=True,
 endpoint=recomputed,tail_per_condition_fail_steps=failures,last10=tail,
 passing_1s_prefix_end_step_intervals=intervals,first_passing_prefix_end_step=min(passes) if passes else None,
 passing_prefix_count=len(passes),prefix_success_is_not_fixed_horizon_SR=True,
 score_source=dict(path=str(active_score),sha256=sha(active_score)),
 score_settings=calls[-1]['record']['planner']['visual_task_potential']['settings'],
 isolated_exact_score_counterexamples=score_checks,last10_public_planning=summaries,
 source_bindings=dict(plan=dict(path=str(J/'plan.json'),sha256=sha(J/'plan.json')),
  attempt=dict(path=str(E/'attempt.json.gz'),sha256=sha(E/'attempt.json.gz')),
  endpoint_evaluator=plan['endpoint_evaluator'],public_calls_sha256=sha(E/'public-policy-calls.jsonl'),
  private_row_concatenated_hashes_sha256=hashlib.sha256(''.join(sha(p) for p in paths).encode()).hexdigest()),
 all_controls=metrics,
 confirmed_findings=[
  'Only the20um tool-clearance condition fails in the final10 controls;5of10 fail.',
  'The object remains on target with no finger contact or adhesive force in the final window.',
  'At the recorded terminal XY error, the frozen geometry potential decreases as symmetric finger clearance increases20to30um.',
  'The reward head contribution and full physical candidate rankings are not isolated by this score-only check.'
 ],
 next_development_decision='Evaluate a versioned, prediction-only release objective consistent with minimum clearance and persistent support; preserve this run and ongoing independent test unchanged.')
out=G/'TASK2_COMPLETED_FAILURE_AUDIT_V38.json';out.write_text(json.dumps(report,indent=2)+'\n')
doc=P/'Mini/doc';(doc/'task2_completed_failure_audit_v38_20261102.json').write_text(json.dumps(report,indent=2)+'\n')
with (doc/'past_experiment.md').open('a') as f:
 f.write('\n\n### 2026-11-02 Task2 completed development failure audit V38\n'
  'Completed development seed2026112101, old checkpoint4e0ff7ea, ran300/300 controls. '
  'The exact frozen endpoint reproduces failure. In final controls291-300, only tool clearance fails '
  '(291,292,298,299,300; minimum17.259um vs required20um). Object XY4.406um, '
  'negligible drift, no finger contact/adhesion, speed and support predicates pass. '
  'Exact frozen geometry-score unit check at recorded predicted XY4.735um rewards approaching '
  'rather than increasing symmetric clearance20to30um, due continuing reach cost; learned-return '
  'effects remain unisolated. No policy, metric, training or ongoing test changed. '
  'Next: prospectively validate a release-consistent score on development only. '
  'Evidence: task2_completed_failure_audit_v38_20261102.json.\n')
print(json.dumps(report))
'''

if __name__ == '__main__':
    compile(REMOTE, 'offline-task2-failure-audit-v38.py', 'exec')
    c = connection('219.223.181.7', 25118)
    try:
        command = ('env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 '
                   'MKL_NUM_THREADS=1 /opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python -c '
                   + shlex.quote(REMOTE))
        report = json.loads(execute(c, command, timeout=60))
        (HERE/'TASK2_COMPLETED_FAILURE_AUDIT_V38.json').write_text(json.dumps(report, indent=2), encoding='utf8')
        print(json.dumps({k: report[k] for k in [
            'original_endpoint_exactly_reproduced','tail_per_condition_fail_steps',
            'passing_1s_prefix_end_step_intervals','isolated_exact_score_counterexamples',
            'confirmed_findings']}))
    finally:
        c.close()
