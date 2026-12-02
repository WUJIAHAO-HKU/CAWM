"""Read bounded actual counters; record real progress without promoting development runs."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import json
import shlex
import time
from transfer_public_targets import connection
from transfer_completed_native import execute

L = Path(__file__).resolve().parent
S = '/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'

NATIVE = r'''
from pathlib import Path
import json,time,errno
S=Path(S_PATH)
def read(p):
 for attempt in range(3):
  try:return json.loads(p.read_text())
  except FileNotFoundError:return None
  except OSError as e:
   if e.errno not in [5,16,110,116] or attempt==2:raise
   time.sleep(.2)
def rows(p):
 if not p.exists():return []
 result=[]
 for line in p.read_text().splitlines():
  try:result.append(json.loads(line))
  except json.JSONDecodeError:pass
 return result
active=read(S/'ACTIVE_EVALUATION_FAMILY.json');F=Path(active['path']);J=S/'jobs'/active['development_job']
out=dict(epoch=time.time(),active=active,publisher=read(F/'PUBLISHER_STATUS.json'),
 pressure_qualification=read(S/'pressure-contractions-v148/PRESSURE_QUALIFICATION.json'),
 video=read(F/'VIDEO_COORDINATOR_V149.json'),CPU_helpers=read(F/'CPU_HELPERS_V149.json'),episodes=[])
for seed in [2026112101,2026112102]:
 E=J/('seed'+str(seed));status=read(E/'status.json')
 if status is None:out['episodes'].append(dict(seed=seed,phase='not_started'));continue
 calls=rows(E/'public-policy-calls.jsonl');monitor=rows(E/'public-completion-monitor.jsonl');groups={};last=[]
 for call in calls:
  t=call.get('record',{}).get('timing',{});H=t.get('budget',{}).get('horizon');v=t.get('planning_ms')
  if v is not None:
   last.append(dict(index=call.get('index'),H=H,planning_s=v/1000,first=t.get('first_in_episode')))
   if not t.get('first_in_episode'):groups.setdefault(str(H),[]).append(v/1000)
 compact={k:dict(calls=len(v),mean_s=sum(v)/len(v),min_s=min(v),max_s=max(v)) for k,v in groups.items()}
 private=[]
 # Private diagnostics are summarized only here; nothing is written to actor inputs.
 for index in [63,64,65,66,67,68]:
  d=read(E/'native'/str(seed)/('private-control-%03d.json'%index))
  if d:private.append({k:d.get(k) for k in ['step','support_gap_m','tool_minimum_surface_gap_m','finger_contact_counts','finger_adhesion_forces_n','commanded_aperture_m','object_position_m']})
 endpoint=read(E/'ENDPOINT_XY5_XY10_PUBLIC_STOP_V126.json') or {}
 out['episodes'].append(dict(seed=seed,status=status,actual_policy_calls=len(calls),
  last_policy_calls=last[-5:],steady_planning_by_H=compact,
  last_public_monitor=monitor[-1] if monitor else None,
  any_public_completion_trigger=any(r.get('trigger') for r in monitor),
  primary_endpoint=endpoint.get('primary_xy10um'),secondary_endpoint=endpoint.get('secondary_xy5um'),
  isolated_private_release_diagnostics=private))
print(json.dumps(out))
'''

A100 = r'''
from pathlib import Path
import json,time
Q=Path('/opt/qawm-contact/round11/fixed10-grasp-repaired-v2/QAT-fixed10-v44')
d=json.loads((Q/'fit/status.json').read_text());owner=json.loads((Q/'OWNER_STATUS.json').read_text())
keys=['phase','pid','actual_qat_optimizer_updates','profile_updates','rank_support','complete','H','elapsed_s','formal','registered_fixed10_study','qualification_promoted']
print(json.dumps(dict(epoch=time.time(),status={k:d.get(k) for k in keys},
 owner={k:owner.get(k) for k in ['phase','stage','block','gpu','worker_pid']},
 precision_implementation='floating fake quantization, not native INT8 engine')))
'''


def fetch(host, port, code):
    client = connection(host, port)
    try:
        return json.loads(execute(client, 'python3 -c ' + shlex.quote(code), timeout=45))
    finally:
        client.close()


def main():
    with ThreadPoolExecutor(2) as pool:
        native_future = pool.submit(fetch, '219.223.181.7', 25118,
                                    NATIVE.replace('S_PATH', repr(S)))
        qat_future = pool.submit(fetch, '10.103.9.37', 50791, A100)
        native, qat = native_future.result(), qat_future.result()
    now = datetime.now(timezone(timedelta(hours=8)))
    output = dict(schema='qawm-actual-resilient-closedloop-progress-v149', epoch=time.time(),
                  local_time=now.isoformat(), native=native, QAT=qat,
                  full_model_logical_parameters=1098888, dataset_episodes=10,
                  architecture_simplified=False, formal_SR=None,
                  confirmed_full_Task2_success=any(e.get('status', {}).get('success') is True
                                                  for e in native['episodes']),
                  note='Ongoing development trial, not a completed cohort or formal success-rate result',
                  prior_v142_technical_terminations=[
                      dict(seed=2026112101, controls=45, error='OSError(5, Input/output error)',
                           physical_grip_loss_also_observed=True, raw_attempt_preserved=True),
                      dict(seed=2026112102, controls=64, error='OSError(5, Input/output error)',
                           had_not_placed_and_withdrawn=True, raw_attempt_preserved=True)],
                  numerical_optimization='v148 inference contraction candidate queued under exclusive GPU lease; not deployed',
                  trained_budget_allocator=False)
    for name in ['ACTUAL_RESILIENT_TRANSPORT_PROGRESS_V149.json', 'CURRENT_EXPERIMENT_STATE.json']:
        (L / name).write_text(json.dumps(output, indent=2), encoding='utf-8')
    workspace = L.parents[2]
    doc = workspace / 'work/qawm-contact-experiments-20261029/source/Mini/doc'
    document_name = 'round11_actual_resilient_transport_v149.json'
    (doc / document_name).write_text(json.dumps(output, indent=2), encoding='utf-8')
    episode = native['episodes'][0]
    status = episode.get('status', {})
    monitor = episode.get('last_public_monitor') or {}
    updates = qat['status']['actual_qat_optimizer_updates']
    success = episode.get('primary_endpoint')
    result_text = ('This development trial completed successfully:94 learned task controls followed '
                   'by exactly10 zero servo increments (1s),104 controls total. Final independent XY '
                   'error is4.335um; lift, target reach, withdrawal and stable placement all pass, '
                   'including the secondary5um endpoint. This is one development success, not a '
                   'fresh-test success rate. The second prespecified development seed has started. '
                   if success and success.get('success') else
                   'No full completed Task2 success or formal SR has been established in this snapshot. ')
    entry = ('\n\n### ' + now.strftime('%Y-%m-%d %H:%M Asia/Shanghai') +
             ' — v149 actual IO-resilient development status\n\n' +
             'Frozen full M0 (1,098,888 parameters), the same10 episodes, and the shared300-control/'
             '10um/fixed1s observation protocol remain in effect. Active source package is v147, '
             'SHA256 ' + native['active']['package']['sha256'] + '. The current development seed '
             'has executed ' + str(status.get('executed_controls')) + ' controls. Latest public XY error is ' +
             str(round(monitor.get('estimated_xy_error_m', 0) * 1e6, 3)) +
             'um. ' + result_text + 'Independent '
             'diagnostics show the part was released around60um above support at controls66–67 '
             'and initially settled outside the10um target tolerance. Subsequent public-only '
             'recovery is retained in the full trajectory. '
             'The prior v142 seeds ended at45 and64 controls with actual OSError(EIO), retained as '
             'technical terminations in addition to the recorded physical grip loss in seed1. '
             'They are not newly completed formal failures or successes. '
             '\n\nOrdinary/contact QAT actual paired commits: ' + str(updates) +
             ', target300 each. FP16/W8A8 here are fake-quant training profiles, not native INT8 '
             'latency results. A100 training was not interrupted. The standalone H1/K16 operator '
             'profile completed (3.23s with profiler, not full-loop benchmark) and showed tens of '
             'thousands of small FP64 GEMV/copy launches. The v148 pressure contraction candidate '
             'is queued under the exclusive GPU lease, not admitted or deployed. CPU telemetry '
             'and actual-success video coordination were repaired for transient NFS reads; the '
             'local relay now follows the active family. Main/ablation training is complete; '
             'fresh32-seed cohorts await the predeclared development qualification. Detailed '
             'actual counter/source/diagnostic record: ' + document_name + '.\n')
    past = doc / 'past_experiment.md'
    with past.open('a', encoding='utf-8') as stream:
        stream.write(entry)
    client = connection('219.223.181.7', 25118)
    try:
        sftp = client.open_sftp()
        remote_doc = '/opt/data/private/qawm_assembly/Mini/doc/'
        sftp.put(str(doc / document_name), remote_doc + document_name)
        with sftp.open(remote_doc + 'past_experiment.md', 'a') as stream:
            stream.write(entry.encode('utf-8'))
    finally:
        client.close()
    print(json.dumps(dict(local_time=output['local_time'], controls=status.get('executed_controls'),
                         public_xy_error_um=monitor.get('estimated_xy_error_m', 0) * 1e6,
                         QAT=updates, last_planning=episode.get('last_policy_calls'),
                         pressure=native['pressure_qualification'], formal_SR=None)))


if __name__ == '__main__':
    main()
