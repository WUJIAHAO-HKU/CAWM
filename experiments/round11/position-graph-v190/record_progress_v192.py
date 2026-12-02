"""Versioned experiment record; preserves prior claims and raw outcomes."""
from pathlib import Path
import datetime,hashlib,json
D=Path(__file__).resolve().parent;L=D.parent;W=L.parents[2]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
train=read(D/'LIVE_TRAIN_V192.json');native=read(D/'LIVE_NATIVE_V192.json')
success=L/'repaired-M0-success-v192';proof=read(success/'PAIRED_ATTEMPT.json')
assert proof['success'] and proof['worker_exit_code']==0
now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
counts=dict(train['owner']['float_counts']);active=train['owner']['variant']
counts[active]=train['train_status']['phase_updates']
counts={v:dict(c,total=sum(c.values())) for v,c in counts.items()}
gpu=read(D/'GPU_BENCHMARK.json')
record=dict(schema='qawm-repaired-development-success-and-graph-qualification-v192',date=now,
 goal_status='active',training=dict(counts=counts,snapshot_epoch=train['epoch'],owner_pid=train['owner']['pid'],
 worker_pid=train['owner']['worker_pid'],owner_process_state=train['owner_proc']['state'],
 owner_pause_reason='Bounded v190-r3 qualification queued after the live H5 transaction; current training worker continues; watchdog resumes owner',
 full_architecture=True,same10_training_episodes=True,final_target_each=600),
 QAT=dict(new_teacher_actual_updates=0,phase=train['qat']['phase'],owner_pid=train['qat']['pid'],old_teacher_preserved_updates=dict(ordinary=178,contact=178)),
 completed_development=dict(variant='M0',actual_training_updates=400,seed=proof['episode_seed'],success=True,
 task_controls=proof['task_controls'],stable_controls=proof['observation_controls'],total_controls=proof['executed_controls'],
 checkpoint_sha256=proof['checkpoint_sha256'],formal_SR=None,old300_cohort_not_pooled=True,
 termination=read(success/'termination_record.json'),timing=read(success/'episode-timing.json'),
 hardware=read(success/'hardware-and-parameters.json'),artifacts=read(success/'ARTIFACTS.json'),
 model_prediction_metrics=read(success/'metrics.json'),video_validation=read(success/'LOCAL_VIDEO_VALIDATION.json')),
 next_native=dict(active=native['active'],current=native['current']),
 inference_candidate=dict(CPU=read(D/'CPU_BENCHMARK.json'),GPU=gpu,
 isolated_speed_ratio_vs_current=gpu['early_KKT_s']/gpu['captured_s'],
 full_H10_comparison=train['h10_comparison'],qualifier=train['gpu_qualifier'],
 native_admitted=False,training_gradient_backend_unchanged=True,
 failed_attempts_preserved=['Initial CUDA capture constant creation','Second full-H10 harness duplicate mixin installation'],
 current_fix='Warmup constant cache; comparison-only idempotent bootstrap; r3 queued behind current training transaction'),
 RGB_supervision=read(D/'RGB_ATTACHMENT_SUPPORT.json'),
 remaining=['Complete repaired600 matched training and freeze checkpoints',
 'Run untouched32 common-condition independent seeds; keep all failures and report uncertainty',
 'Fresh repaired600 teacher QAT, PTQ/float and deployed FP16/W8A8 comparisons',
 'Qualify and measure whole-planner speed before inference package adoption',
 'Learned allocator and resource/ranking/representation evidence remain incomplete',
 'Reconcile verified Task1 evidence and final paper only with attributable completed results'])
write(D/'EXPERIMENT_RECORD_V192.json',record)
doc=W/'work/qawm-contact-experiments-20261029/source/Mini/doc'
write(doc/'round11_repaired_development_success_and_graph_qualification_v192.json',record)
history=doc/'past_experiment.md'
heading='## 2026-11-04: repaired400 M0 completes Task2 and actual model-overlay videos v192'
paragraph='''

{heading}

The repaired400 full M0 checkpoint a36d890a...f589c1 completed development seed2026112101 successfully:67 learned controls plus10 fixed stability controls,77 total. The public RGB/robot-state completion trigger estimated XY7.945um and tool clearance26.887um; the fixed1s observation completed and offline scoring passed. Full source, checkpoint and raw outcomes remain bound. This is one completed development trial, not an independent final SR or evidence of SR>80percent. The original300-checkpoint successes/failures remain a separate cohort. The next repaired400 development seed2026112102 is running.

Both requested visualizations have been rendered from actual logged tensors and SHA-verified locally:dualRGB+GRU128+contact graph (234frames,30fps) and candidate/imagined trajectories over actual RGB (1080frames,30fps). Belief overlays retain the last learned state during the fixed stability observation, explicitly labeled; GRU coordinates are not attention. The trajectory video includes actual scores and distinguishes returned MPPI sequences from highest-scoring sampled candidates. Future RGB is not synthesized. A separate offline exporter measures posterior and actually-executed one-step forecasts against private diagnostics, with cube-symmetry-aware orientation and per-frame provenance. Private diagnostics remain outside training/policy/termination. Unexecuted future actions are not compared against later replanned execution.

All four variants have completed400 actual updates. At snapshot {snapshot}, M0 is at{total} with H1={h1},H5={h5},H10={h10}; A1/A2/A3 remain400 and continue the matched schedule. The live H5 worker is not paused. Supervisor681930 is temporarily stopped by bounded qualification owner685515, which waits for the worker to checkpoint and has an independent resume watchdog. New repaired600-teacher QAT remains0, automatically waiting for M0all600; original-teacher ordinary/contact178 are preserved separately.

The CUDA Graph position-QP proposal passed72 CPU and72 GPU cases. GPU isolated aggregate time was0.049285s versus current early-KKT0.215168s (4.366x); cold capture0.056-0.087s is separate. Full active-set enumeration and physical constraints remain. Initial capture and duplicate-mixin harness failures are retained; r3 fixes the harness and queues the complete B4H10 comparison. This candidate is not deployed and makes no full-MPPI speed claim. Actual native successful episode walltime2398.94s for7.7 simulated seconds confirms planning speed remains unresolved.

The RGB-supervision audit finds171 positive any-finger attachment frames across the existing10 demonstrations. M0's100 repaired H1 updates contain157 positive bag instances in84 commits. These are RGB co-motion/attachment positives with a noisy-OR contact objective; they do not identify an occluded individual edge or provide calibrated contact truth. No additional labels or trajectories were added. Full record:round11_repaired_development_success_and_graph_qualification_v192.json.
'''.format(heading=heading,snapshot=now,total=counts['M0']['total'],h1=counts['M0']['H1'],h5=counts['M0']['H5'],h10=counts['M0']['H10'])
if heading not in history.read_text(encoding='utf-8'):
 with history.open('a',encoding='utf-8') as f:f.write(paragraph)
handoff=L/'rigid-position600-v182/GOAL_HANDOFF.json';old=read(handoff)
backup=handoff.with_name('GOAL_HANDOFF_v189_snapshot.json')
if not backup.exists():write(backup,old)
old.update(schema='qawm-active-paper-goal-handoff-v192',latest_update=now,latest_record=str(D/'EXPERIMENT_RECORD_V192.json'))
old['training'].update(phase='M0_H5_training_continues_bounded_speed_qualification_queued',latest_verified_counts=counts,
 snapshot_epoch=train['epoch'],owner_temporarily_paused_for_qualification=True,live_worker_pid=train['owner']['worker_pid'])
old['native_package'].update(worker_pid=native['active']['worker_pid'],seed=native['active']['seed'],observed_controls=native['current']['executed_controls'])
old['latest_repaired_success']=record['completed_development']
old['speed_candidate_v190']=record['inference_candidate']
old['QAT_new_queue']['phase']=train['qat']['phase']
old['monitor_actions']=[x for x in old['monitor_actions'] if 'New candidate v189' not in x]
old['monitor_actions']+=['Read v190 GPU_SLOT_R3_STATUS and H10_GPU_R3_COMPARISON; qualifier685515 resumes float owner681930 automatically; do not restart the live H5 worker.',
 'v190 has isolated GPU speed evidence only; do not alter active v186 episodes. Require full-chain and native identical-input qualification before a new package.',
 'Repaired400 M0 seed2026112101 completed successfully with both actual model overlay videos; do not pool with original300 results or final32 cohort.']
write(handoff,old)
print(json.dumps(dict(record=str(D/'EXPERIMENT_RECORD_V192.json'),training=counts,goal='active',completed_development_seed=proof['episode_seed']),ensure_ascii=False))
