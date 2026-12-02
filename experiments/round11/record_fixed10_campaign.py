"""Record real matched-data training updates and the prospective evaluation handoff."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
c=connection('10.103.9.37',50791)
try:
 code=r'''from pathlib import Path
import json,time
D=Path('/opt/qawm-contact/round11/full-task-fixed10-matched-v1')
read=lambda p:json.loads(Path(p).read_text())
result=dict(schema='fixed10-actual-start-evidence-v1',training_episodes=10,observations=682,actions=672,
 episode_ids=[e['episode_id'] for e in read(D/'SNAPSHOT10.json')['episodes']],
 data=read(D/'DATA_READY.json')['manifests'],training={},
 comparison='Warm-start fixed10 task fine-tuning, not from-scratch10-demo learning',
 full_main_neural_architecture_unchanged=True,epoch=time.time())
for variant in ['M0','A2']:
 p=D/'runs'/variant/'H1';status=read(p/'status.json');protocol=read(p/'protocol.json')
 lines=(p/'training.jsonl').read_text().splitlines();last=json.loads(lines[-1]) if lines else None
 result['training'][variant]=dict(status={k:v for k,v in status.items() if k in ['pid','phase','phase_updates','actual_optimizer_updates_this_block','elapsed_s','error']},
  logical_parameters=protocol['logical_parameters'],trainable_parameters=protocol['trainable_parameters'],
  effective_batch=protocol['effective_batch'],last_actual_training_update=last,
  initial_checkpoint=read(D/'initializers'/variant/'INITIALIZATION.json'))
(D/'ACTUAL_TRAINING_START_EVIDENCE.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
'''
 evidence=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30))
 (H/'FIXED10_ACTUAL_TRAINING_EVIDENCE.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
 print(json.dumps({k:dict(updates=v['status'].get('phase_updates'),logical_parameters=v['logical_parameters'],trainable_parameters=v['trainable_parameters']) for k,v in evidence['training'].items()}))
finally:c.close()
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 N='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v1'
 with s.open('/opt/data/private/qawm_assembly/Mini/doc/fixed10_matched_task2_campaign_20261102.json','w') as f:f.write(json.dumps(evidence,indent=2))
 with s.open('/opt/data/private/qawm_assembly/Mini/doc/past_experiment.md','a') as f:
  f.write('\n\n### 2026-11-02: User freezes10 complete600Hz TRAIN trajectories for primary SR and ablations\n\n'
   'Training is now fixed to10 successful TRAIN episodes,682 dual-RGB observation timestamps and672 actual actions. '
   'Future recordings are excluded. Owned native collection was stopped; all recordings/checkpoints remain preserved. '
   'The old9-episode fine-tune and short-data A2 continuation yielded resources to a matched fixed10 campaign. '
   'A100 GPU0 runs full M0 then A3(residual removed); GPU1 runs A2(pooled relation MLP) then A1(history carry removed). '
   'M0/A2 strictly warm-start their own equally trained H5 parents(5000 grounding,100H1,100H5). A1/A3 instantiate their actual constructors and explicitly transfer retained M0-H5 weights; these are ablation initializers with zero new-task updates, not trained-variant results. '
   'All variants use batch4 and100 actual motion-bearing optimizer updates perH1/H5/H10, identical frozen RGB weak supervision, original scalar rewards and full physical objective. '
   'Full M0 retains all1,098,888 trainable parameters. This comparison includes historical pretraining; it is not a claim of training from scratch on10 demonstrations. '
   'Exclusive4090 queue receives immutable checkpoint exports automatically. First observed>=10-update progress checkpoints run only on2 fresh development resets during training; completed H1 interim exports are separate. '
   'Final H10 checkpoints are fixed before results and evaluated on the same32 prespecified fresh nominal ungrasped resets,300 controls each, H5/K16/I1 FP32. '
   'Native physics600Hz/60steps percontrol is shared with the dataset. Endpoint definition and1s stable tail are retained. Private native geometry is sampled at10Hz boundaries, not advertised as full-rate QA. '
   'Perception/planning failures remain assigned task failures; infrastructure/runner exceptions are recorded separately and cannot be reported as measured policy SR. '
   'No teacher actions, truth inputs, early-success termination, or final-test-based checkpoint selection are introduced. No Task2 learned-policy SR has completed at this record. '
   'Actual first updates and source/checkpoint/data bindings are in fixed10_matched_task2_campaign_20261102.json.\n')
 print('Native experiment journal and actual evidence saved.')
finally:s.close();c.close()
