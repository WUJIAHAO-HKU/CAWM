"""Record the actual failed restart, observation repair and queued native work."""
from pathlib import Path
import datetime,json,shlex,subprocess,sys
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
subprocess.run([sys.executable,str(HERE/'record_priority_h10_pipeline_v1.py')],check=True)
v=json.loads((HERE/'ROUND11_LATEST.json').read_text(encoding='utf-8'));a=v['A100'];n=v['native']
value=dict(schema='qawm-contact-consistent-RGB-mainline-progress-v1',recorded_at=datetime.datetime.now().astimezone().isoformat(),
 actual_training_counts={k:x['actual_committed_updates'] for k,x in a['training'].items()},
 actual_A2_development=n['actual_A2_native_status'],
 original_terminal_first_control=n['terminal_first_control_diagnosis'],
 failed_search_restart_CPU=n['bounded_restart_CPU_replay'],
 position_only_RGB_reconciliation=n['terminal_position_only_RGB_fit'],
 new_observer_actual_CPU_replay=n['contact_consistent_observer_CPU_replay'],
 inference_context_cache_actual_CPU_check=n['static_residual_context_cache_CPU'],
 new_native_trial=n['contact_consistent_trial_owner'],new_native_GPU_replay=n['contact_consistent_trial_GPU_replay'],
 new_native_actual_execution=n['contact_consistent_trial_native'],
 queued_context_cache=n['static_residual_cache_pending_native_activation'],
 independent_nominal_final_reset_catalogue=n['formal_nominal_final_reset_catalogue'],
 formal_QAT_updates=a['formal_QAT_updates_by_recipe'],QAT_owner=a['QAT_owner'],
 native_development_variants_not_a_matched_architectural_result=True,
 formal_Task2_SR=None,complete_pick_place_release_success_not_yet_established=True,
 no_new_direct_positive_label_gate=True,
 next=['Let actual A2 native trial reach endpoint/failure without restarting it because its status is old',
       'Run the queued GPU replay with the contact-consistent observer and its actual original candidate catalogue; a valid full-model result automatically starts the actual300-control trial',
       'Validate cached-versus-uncached complete native first planning call before sending any action; no GPU speedup claimed from the CPU equality check',
       'After new observer GPU/native qualification, align full-teacher native transfer and ordinary/contactFP16/W8A8QAT with the same observer and target-plane rule before formal export',
       'Continue actual frozen M0/A2 float training; actualA2completion hands GPU1 to A1/A3; actualM0completion gates formal QAT',
       'Resume own-seed CPU grounding after higher-priority native work under the native lease; return only real completed own checkpoints',
       'Use the untouched128nominal final resets only after all model/configuration choices are frozen; held prediction starts never count as full-task SR'])
raw=json.dumps(value,indent=2)+'\n';(HERE/'CONTACT_OBSERVER_MAINLINE_PROGRESS.json').write_text(raw,encoding='utf-8')
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 doc='/opt/data/private/qawm_assembly/Mini/doc'
 with s.open(doc+'/experiment_20261102_contact_consistent_observer.json','w') as f:f.write(raw)
 heading='### 2 November 2026: locate first-control failure and recover a causal contact-consistent visual belief'
 note=(heading+'\n\n'
  'Actual original terminal candidates and a fresh bounded cold restart were replayed on CPU using only27recorded dual-RGB/robot observations. The stored bank was reconstructed within5.96e-8in action components using an explicitly declared inverseAR1replay, not a claim to reproduce CUDA RNG on CPU. Both16candidate banks still failed: every first predicted physical control was invalid. This negative result was retained; its unused queued GPU repetition was cancelled and CPU-cohort resumption executed through the owner finally block. The active A2 native run was not interrupted.\n\n'
  'A separate complete first-control diagnosis found current estimated CAD gaps20.479um,-2.343um,7.204um for the two fingers/support. Both the original learned first action and a zero-control prediction failed physical validity. The original neural/track pose intersected the known right-finger geometry by2.343um. This is a conflict in an estimated pose, not evidence that the simulator actually penetrated. Position auditing recorded invalid intermediate corrections; no constraint was relaxed or validity promoted.\n\n'
  'A position-only constrained RGB/CAD optimization retained the original3px per-view bound. Two starts failed to find a feasible result; attempted corrections increased at least one view residual above3px and still left overlap. This does not prove global joint-pose infeasibility. No optimized point was installed, no tolerance changed, and no target/contact truth was used.\n\n'
  'The new observer candidate instead treats a fresh image-derived pose inconsistent with known CAD as a missing measurement. It retains the current RGB encoder/features, recomputes the full node/edgeROI, graph, fusion and GRU using the same previous hidden state, retains current robot telemetry, invalidates the unreliable RGB tracking anchor and preserves the original0.8confidence decay. The original executed-action H1 world-model prior then supplies a state only when its own physical/finite checks pass. It remains explicitly nonfresh. No neural module, learned tensor, contact label, physical flag, horizon or confidence lifetime is removed/promoted.\n\n'
  'The actual CPU replay completed all27public frames. It rejected current pose measurements only atframes21and26. Both original-world H1 priors were physically valid; fresh geometry remainedfalse on those frames, while the resulting history beliefs had valid geometry/velocity. Confidence was0.7632and0.7931, respectively. The final estimated right-finger gap became+1.474um and support gapabout0.000873um. These are model-estimated consistency results, not ground-truth pose accuracy or Task2success.\n\n'
  'A separate inference-only common-subexpression optimization caches residual_head(context,action) inside each control, since context/action and weights are unchanged through its microsteps. The actual load-conditioned adapter, all physics/constraint iterations and steps remain active. It is disabled for autograd/training, reference physics and unqualified precision-specific head classes. CPU H1comparison on the actual repaired belief found exact equality in all13tensor prediction fields and physical validity, with10callbacks but1raw-head evaluation. This is numerical evidence and reduced repeated work, not a GPU latency claim.\n\n'
  'The pending M0-H5 native source was atomically rebound to a new package carrying the observer, bounded optimizer restart and FP32 inference cache. The reference side of its first complete native MPPI check remains uncached; sending the first action requires the original matched reference/accelerated check. After the active A2 run actually exits and the GPU is idle, the new coordinator replays the original terminal inputs on GPU and automatically starts the full300-control developer trial only if a complete valid plan is produced. The actual fully trained M0 export retains priority. This is still a5000/100/100/0H5development checkpoint, not the formal full H10 teacher.\n\n'
  'Existing independent validation/prediction acquisition was discovered under its original reserved IDs. Its declared held/contact initializations are for prediction evaluation and were not copied into formal training or relabelled as full-grasp SR. The initial attempted conversion of nearby developer reset literals was stopped before producing a catalogue. A separate final128catalogue now uses the already reserved2026111701..2026111828IDs, with nominal300um approach varied250-350um, objectXY±15um, relative handXY±10um and opening120-180um. It starts ungrasped and uses the unchanged camera/material/physics,300controls and last10stable endpoint. All reset literals and distributions were frozen before any final task outcome. No simulator/reset physical QA or final test has yet been executed for those literals; assigned failures may not be resampled away.\n\n'
  'The main GPU float sources and training recipe remain unchanged. Actual current counters are '+json.dumps(value['actual_training_counts'])+'. Formal QAT still has0updates and waits for the actual complete M0. The prospective teacher/native/QAT workflow must adopt the same observer only after its actual GPU/native qualification; the currently activev14/v7handoffs were not silently changed. A1/A3 still wait for actual A2training completion/teardown. No complete Task2pick/place/release success or formal SR is established. See companion JSON for actual worker, source and counter evidence.\n')
 code="from pathlib import Path;p=Path(%r);h=%r;t=%r;old=p.read_text();p.open('a').write(('\\n'+t) if h not in old else '');print('journal_updated')"%(doc+'/past_experiment.md',heading,note)
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=30).strip())
finally:s.close();c.close()
print(json.dumps(dict(counts=value['actual_training_counts'],A2_controls=(value['actual_A2_development'] or {}).get('executed_controls'),
 CPU_observer_phase=(value['new_observer_actual_CPU_replay'] or {}).get('phase'),
 native_trial_phase=(value['new_native_trial'] or {}).get('phase'),QAT_updates=value['formal_QAT_updates'])))
