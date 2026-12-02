"""Register prospective Task2 conditions without modifying a frozen execution package."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path
import json
import shlex
import sys
from transfer_public_targets import connection
from transfer_completed_native import execute

L = Path(__file__).resolve().parent
S = '/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'

REMOTE = r'''
from pathlib import Path
import hashlib,json,time
S=Path(ROOT_PATH)
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
active=read(S/'ACTIVE_EVALUATION_FAMILY.json');F=Path(active['path'])
base=read(F/'BASE_PLAN.json');campaign=read(F/'CAMPAIGN_CONTRACT.json');protocol=read(F/'PROTOCOL.json')
package=active['package'];assert sha(Path(package['path'])/'source-manifest.json')==package['sha256']
seeds=campaign['test_seeds'];assert len(seeds)==len(set(seeds))==32
dev_seeds=protocol['development_acceptance']['episode_seeds'];assert not set(seeds)&set(dev_seeds)
endpoint=base['endpoint_protocol'];assert endpoint['xy_tolerance_m']==10e-6
scene=read(Path(base['native_scene']['path'])/'scene-config.json')
assert scene['adhesion_mode']=='synthetic-finite-range'
assert scene['adhesion_range_m']==.5e-6
assert scene['physics_hz']==600 and scene['control_hz']==10
variants=[]
for variant in ['M0','A1','A2','A3']:
 source=S/'jobs'/(variant+'-synchronous-H10');plan=read(source/'plan.json');receipt=read(source/'training-receipt.json')
 assert all(receipt['actual_phase_updates'].get('H'+str(h))==100 for h in [1,5,10])
 assert sha(source/'checkpoint.pt')==plan['checkpoint']['sha256']
 job=S/'jobs'/active['formal_job_names'][variant]
 assigned=list(job.glob('ASSIGNED-*.json'))
 published=read(job/'plan.json') if (job/'plan.json').exists() else None
 if published:
  assert published['episode_seeds']==seeds and published['checkpoint']['sha256']==plan['checkpoint']['sha256']
 variants.append(dict(variant=variant,checkpoint=plan['checkpoint'],formal_job=str(job),
  actual_phase_updates=receipt['actual_phase_updates'],published=published is not None,actual_assigned=len(assigned)))
development=[]
for seed in dev_seeds:
 E=S/'jobs'/active['development_job']/('seed'+str(seed))
 development.append(dict(seed=seed,status=read(E/'status.json') if (E/'status.json').exists() else None,
  actual_completed_attempt=read(E/'PAIRED_ATTEMPT.json') if (E/'PAIRED_ATTEMPT.json').exists() else None))
print(json.dumps(dict(epoch=time.time(),active=active,package_hash_verified=True,variants=variants,
 planned_test_seeds=seeds,independent_tests_disjoint_from_development=True,development=development,
 acceptance=protocol['development_acceptance'],publisher=read(F/'PUBLISHER_STATUS.json'),
 endpoint=endpoint,budget=base['budget'],horizon_allocator_contract=base['horizon_allocator_contract'],
 physical_condition=dict(scene=base['native_scene'],full_native_condition_sha256=base['full_native_condition_sha256'],
  adhesion_mode=scene['adhesion_mode'],range_m=scene['adhesion_range_m'],
  finger_peak_n=scene['finger_adhesion_peak_n'],table_peak_n=scene['table_adhesion_peak_n'],
  physics_hz=scene['physics_hz'],control_hz=scene['control_hz']),
 actual_fresh_formal_SR=None)))
'''


def main():
    client = connection('219.223.181.7', 25118)
    try:
        proof = json.loads(execute(client, 'python3 -c ' + shlex.quote(
            REMOTE.replace('ROOT_PATH', repr(S))), timeout=45))
        now = datetime.now(timezone(timedelta(hours=8)))
        request = dict(
            schema='qawm-prospective-separated-Task2-evaluation-conditions-v152',
            local_time=now.isoformat(), user_requested_primary_condition='No persistent adhesion for initial main-model evaluation',
            primary=dict(condition_id='finite_range_native600_v1',
                         execution_condition=proof['physical_condition'],
                         variants=['M0', 'A1', 'A2', 'A3'],
                         frozen_models=proof['variants'],
                         independent_reset_seeds=proof['planned_test_seeds'],
                         episodes_per_variant=len(proof['planned_test_seeds']),
                         paired_reset_and_sensor_conditions=True,
                         include_all_assigned_policy_successes_and_failures=True,
                         checkpoint_selection_precedes_fresh_test_outcomes=True,
                         no_QAT_completion_dependency_for_FP32_evaluation=True,
                         success_definition=proof['endpoint'],
                         observation_controls=10, control_hz=10, maximum_controls=300),
            followup=dict(condition_id='persistent_adhesion_challenge_unfrozen',
                          requested_baseline_condition='Persistent adhesion',
                          matched_comparison_requires=['QAWM-Contact', 'external_baselines'],
                          same_native_adhesion_law_parameters_resets_sensors_and_endpoint=True,
                          checkpoint_adaptation_is_separately_labeled=True,
                          parameters_or_execution_not_yet_frozen=True,
                          currently_launched=False),
            direct_cross_condition_SR_comparison_valid=False,
            separate_condition_result_ledgers_required=True,
            frozen_package_or_inflight_episode_modified=False,
            original_two_development_acceptance_retained=proof['acceptance'],
            current_readiness=proof,
            actual_formal_trials_started=sum(v['actual_assigned'] for v in proof['variants']),
            formal_SR=None)
        destination = L / 'FORMAL_CONDITION_REGISTRATION_V152.json'
        destination.write_text(json.dumps(request, indent=2), encoding='utf-8')
        doc = L.parents[2] / 'work/qawm-contact-experiments-20261029/source/Mini/doc'
        name = 'round11_formal_conditions_v152.json'
        (doc / name).write_text(json.dumps(request, indent=2), encoding='utf-8')
        entry = ('\n\n### ' + now.strftime('%Y-%m-%d %H:%M Asia/Shanghai') +
                 ' — Formal Task2 finite-range evaluation and separate persistent challenge\n\n'
                 'User requests no persistent adhesion for the initial main-model evaluation. '
                 'The existing frozen condition already uses synthetic finite-range attraction '
                 '(0.5um range,4nN fingers,2nN support), not persistent attachment or zero adhesion. '
                 'Keep the current full frozen M0/A1/A2/A3 checkpoints, paired32 independent '
                 'test resets,10um primary endpoint,300-control limit and fixed1s observation. '
                 'Main FP32 testing need not wait for QAT. All four completed H1/H5/H10 '
                 '100/100/100 update receipts and checkpoint hashes were rechecked. '
                 'The existing publisher automatically releases formal tests after the two '
                 'prespecified development trials finish with at least one success; the first '
                 'has succeeded, the second is running. No gate, checkpoint, active package or '
                 'running control is changed by this registration.\n\n'
                 'Later baseline evaluation with persistent adhesion is a distinct challenge '
                 'condition; include the same QAWM checkpoint under that same condition for '
                 'comparative claims. A finite-range main-model SR versus a persistent-adhesion '
                 'baseline SR is not a matched method comparison. Persistently adhesive law '
                 'and parameters remain unimplemented/unfrozen in this registration. No new '
                 'persistent-adhesion episode was launched. Complete registration and actual '
                 'readiness snapshot: ' + name + '.\n')
        with (doc / 'past_experiment.md').open('a', encoding='utf-8') as stream:
            stream.write(entry)
        sftp = client.open_sftp()
        sftp.put(str(destination), S + '/FORMAL_CONDITION_REGISTRATION_V152.json')
        remote_doc = '/opt/data/private/qawm_assembly/Mini/doc/'
        sftp.put(str(doc / name), remote_doc + name)
        with sftp.open(remote_doc + 'past_experiment.md', 'a') as stream:
            stream.write(entry.encode('utf-8'))
        print(json.dumps(dict(registered=True, condition=request['primary']['condition_id'],
                              episodes_per_variant=32, formal_trials_started=request['actual_formal_trials_started'],
                              development=[dict(seed=e['seed'], success=(e['actual_completed_attempt'] or {}).get('success'),
                                                controls=(e['status'] or {}).get('executed_controls')) for e in proof['development']],
                              package_and_four_checkpoints_verified=True,
                              actual_fresh_formal_SR=None)))
    finally:
        client.close()


if __name__ == '__main__':
    main()
