"""Append the measured protocol/recording handoff to project ledgers."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,time,hashlib
from controller_status_io_v72 import atomic_json
from transfer_public_targets import connection
L=Path(__file__).resolve().parent
ROOT=L.parents[2]
DOC=ROOT/'work/qawm-contact-experiments-20261029/source/Mini/doc'
live=json.loads((L/'RECORDED_PUBLIC_STOP_LIVE_V128.json').read_text(encoding='utf-8'))
n=live['native'];a=live['a100']['records']['OWNER_STATUS.json'];qat=a['actual_status']
current=n['evaluation'].get('current') or {}
controls=current.get('executed_controls',0)
active=n['start']['active_family']
progress=dict(schema='qawm-public-stop-and-actual-model-video-progress-v129',epoch=time.time(),
 local_time=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
 user_authorization=['Maximum300controls including observation; public dualRGB+robot completion then fixed1s observation; allmodels same rule',
 'After actual successful closed loop produce original-RGB overlays of GRU/contactgraph and candidate/worldmodel predictions'],
 maximum_controls=300,observation_controls=10,control_hz=10,physics_hz=600,
 primary_xy_tolerance_m=1e-5,secondary_xy_tolerance_m=5e-6,
 endpoint='Public fresh dualview placement/withdrawal trigger, then exactly10zero servo increments, isolated final scoring',
 all_models_shared=True,observation_time_in_timeout=True,
 old_fixed300_development_interruption_preserved=True,
 two_zero_control_SDK_bootstrap_failures_preserved=True,
 SDK_repair='Restored existing local_runtime.sh, activate_graphics.sh, graphics LD_LIBRARY_PATH and OMNI_KIT_ACCEPT_EULA=YES',
 package=active['package'],active_family=active,
 native_owner_pid=n['evaluation']['pid'],native_worker_pid=n['evaluation'].get('worker_pid'),
 native_status=current,actual_completed_controls=controls,actual_tensor_receipts=n['trace_files'],
 full_model_logical_parameters=1098888,model_architecture_weights_data_objectives_search_unchanged=True,
 actual_full_model_CPU_integration_passed=True,public_stop_CPU_tests_passed=10,
 actual_public_RGB_replay_trigger_control=37,replay_is_not_new_native_success=True,
 tensor_recording_CPU_checks=json.loads((L/'VISUALIZATION_CPU_CHECKS_V128.json').read_text(encoding='utf-8')),
 actual_tensor_QA=json.loads((L/'actual-overlay-preview-v129/ACTUAL_OVERLAY_QA.json').read_text(encoding='utf-8')),
 development_preview_encoded_and_decoded=True,development_preview_is_incomplete=True,
 successful_video_delivery_waits_actual_independent_endpoint_pass=True,
 approved_renderer=dict(version=129,path=str(L/'render_model_visualization_v129.py'),sha256=hashlib.sha256((L/'render_model_visualization_v129.py').read_bytes()).hexdigest(),
  view_order=['fixed_detail','wrist'],future_RGB_generated=False,GRU_is_actual128coordinates_not_attention=True,
  video1='Original dualRGB+projected contact relations+actual128hidden heatmap',
  video2='Actual16candidate5step tool/cube futures+predicted cube wireframe+loggedscores+returnedsequence',
  legacy_v128_automatic_visualization_is_unreviewed_and_mislabels_camera_views=True,
  approved_remote_subdirectory='visualization-v129'),
 video_coordinator=json.loads((L/'VIDEO_COORDINATOR_START_V129.json').read_text(encoding='utf-8')),
 video_delivery=json.loads((L/'VIDEO_DELIVERY_START_V129.json').read_text(encoding='utf-8')),
 QAT=dict(owner_pid=a['pid'],worker_pid=a['worker_pid'],actual_qat_optimizer_updates=qat['actual_qat_optimizer_updates'],
  profile_updates=qat['profile_updates'],rank_support=qat['rank_support'],training_untouched=True,target_commits_per_recipe=300),
 formal_SR=None,all_four_independent32_results_pending=True,
 actual_new_protocol_full_native_success=None,
 paper=dict(main_pages=10,supplementary_pages=6,compiled_twice_with_XeLaTeX=True,
  Task2_edited_pages_visually_checked=[8,3],Times_New_Roman_retained=True,LaTeX_errors=False),
 app_goal_last_reported_status='blocked',server_controllers_continue=True,goal_requirements_complete=False)
name='round11_goal_progress_20261103_v129.json'
atomic_json(DOC/name,progress);atomic_json(L/'PUBLIC_STOP_VIDEO_PROGRESS_V129.json',progress)
old=L/'CURRENT_EXPERIMENT_STATE.json'
if old.exists() and not (L/'CURRENT_STATE_BEFORE_PUBLIC_STOP_V129.json').exists():
 (L/'CURRENT_STATE_BEFORE_PUBLIC_STOP_V129.json').write_bytes(old.read_bytes())
atomic_json(old,progress)
next_actions=dict(schema='qawm-public-stop-video-next-actions-v129',active_family=active,
 immediate=['Keep real M0recorded development worker running;300ismaximum, not requiredcontrols. Public completion starts10intervalobservation and ends once scored.',
 'Actual success launches CPU renderer-v129; deliver only visualization-v129 videos with fixed_detail thenwrist labels. Preserve unreviewedv128render separately.',
 'Publisher20217requiresboth prespecified development attempts/minimum1success before publishing M0/A1/A2/A3 original32fresh paired tests.',
 'Keep QATowner610240/worker614625 and resumed pending gradients/sampler untouched; bothrecipes must reach300real paired commits.',
 'Use common new termination/10umprimary+5umsecondary endpoint for float,ablations,PTQ,QAT. Formal timings must disable video capture and still need standalone no-Isaac measurements.'],
 video_CPU_coordinator_pid=progress['video_coordinator']['pid'],video_local_relay_pid=progress['video_delivery']['pid'],
 independent_SR_target='M0>=26/32actual new independent trials; all32outcomes per eachmatched ablation; no result yet',
 training_architecture_complete=True,formal_results_complete=False,app_goal_last_reported_status='blocked')
atomic_json(L/'CONTINUATION_NEXT_ACTIONS_V129.json',next_actions)
text='''

### 2026-11-03 Public completion, fixed1s observation and actual-model RGB videos V129
The user explicitly replaces required300actions with a300-control timeout that includes the post-task observation. The shared public-only monitor fits current dualRGB cube geometry and the visible target marker, uses declared CAD/public robot telemetry for conservative tool clearance, and requires two consecutive public confirmations plus observed lift. It then performs exactly10zero normalized command increments with the existing servo and600Hz physics; private scoring cannot extend/restart the window or change actions. Isolated endpoint scoring retains10umprimary/5umsecondary and all original lift/support/toolclearance/contact/adhesion/velocity/angular/drift thresholds. All float/ablation/precision comparisons use the same rule. Ten CPU state-machine/private-boundary/timeout tests and actual full1098888parameter CPU integration passed; the old recorded public history first triggers at37controls, which is a replay check rather than a new native success.
The old fixed300development episode was explicitly superseded with its partial trace retained. First launch attempts under v126exited at0controls because the launcher omitted the established Isaac shell/EULA environment; both original technical-failure records remain. V128restores the working runtime/graphics environment and has actually started the complete model, worker20263/owner20222. The most recent saved point has %dexecuted controls and %dactual model-tensor receipts. No new full endpoint success or independent formal SR is claimed at this point. Publisher20217waits for both fixed development seeds and at least one actual success before publishing the original32fresh resets for each full/ablation checkpoint. The new owner separates nonzero-exit infrastructure failures from task-SR outcomes.
The requested videos now have read-only development instrumentation: actual GRU128,4x64nodes,3x32edges, contact probabilities, and actual16x5candidate world-state predictions are detached to CPU without extra model calls or RNG changes. Actual CPU fixture checks and a real recorded control2tensor/projection check passed. Two encoded real-prefix preview videos (21and105frames) were decoded and visually inspected. They are explicitly incomplete development previews. The approved standalone CPU renderer-v129respects frozen sensor order fixed_detail,wrist; projects tool/cube candidate futures and predicted cube wireframes through the original per-frame optical+Z calibration; and distinguishes highest-score samples from returned MPPI sequences. After a real endpoint pass it generates the final two MP4files in visualization-v129; local relay46316downloads them only after verified actual-success metadata. GRU activations are not called attention and predicted states are not represented as generated future RGB. The older automatic visualization-v128output has unreviewed reversed camera labels and is excluded from delivery. Formal inference recording remains disabled; integrated simulator-side metrics still do not replace standalone no-Isaac timing.
QAT continues untouched with ordinary/contact each at62real paired optimizer commits in this snapshot, with62contributions per FP16/W8A8profile; contact has2435ranked pairs and62nonzero-ranking-gradient commits. A separate live process check shows pending cursor advancing to11/W8A8ranking and fresh fit/status.json, so the long H10component is running rather than frozen at62. App Goal remains blocked in the tool while the server controllers continue; no requirement is marked achieved.
Task2termination text was updated in the existing main/supplement files. Both PDFs were compiled twice in place using XeLaTeX, Times New Roman retained, with no LaTeXerrors/unresolvedreferences/overfullhboxes; edited mainpage8andsupplementpage3were visually checked. Main10pages,supplement6pages. Evidence: %s.
'''%(controls,n['trace_files'],name)
if 'Public completion, fixed1s observation and actual-model RGB videos V129' not in (DOC/'past_experiment.md').read_text(encoding='utf-8'):
 with (DOC/'past_experiment.md').open('a',encoding='utf-8') as f:f.write(text)
c=connection('219.223.181.7',25118)
try:
 s=c.open_sftp();remote='/opt/data/private/qawm_assembly/Mini/doc/'
 s.put(str(DOC/name),remote+name)
 with s.open(remote+'past_experiment.md','rb') as f:prior=f.read().decode('utf-8')
 if 'Public completion, fixed1s observation and actual-model RGB videos V129' not in prior:
  with s.open(remote+'past_experiment.md','a') as f:f.write(text.encode('utf-8'))
 F=active['path'];s.put(str(L/'render_model_visualization_v129.py'),F+'/render_model_visualization_v129.py')
 with s.open(F+'/APPROVED_VISUALIZATION_RENDERER_V129.json','w') as f:f.write(json.dumps(progress['approved_renderer'],indent=2))
finally:c.close()
print(json.dumps(dict(saved=str(DOC/name),actual_controls=controls,trace_files=n['trace_files'],formal_SR=None),ensure_ascii=False))
