"""Remove optional acquisition from the critical path using an honest cutoff.

Every public, checked TRAIN shard already transferred at the cutoff is included.
Failed safe prefixes remain eligible; pending attempts are explicitly deferred.
No target, update budget, architecture or measured result is fabricated.
"""
import hashlib
import json
from pathlib import Path
import shlex
import sys

from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
T='/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference'


def main():
    c=connection('10.103.9.37',50791);s=c.open_sftp()
    try:
        source=s.open(T+'/phase-H10/finalize_h10_rgb_phase.py').read().decode()
        start=source.index('def terminal_cohorts():')
        end=source.index('\n\ndef finalize(outcomes):',start)
        source=source[:start]+'''def terminal_cohorts():
    cutoff=read(PHASE/'DATA_CUTOFF_20261102.json')
    results=[]
    for cohort in cutoff['cohorts']:
        name=cohort['name'];state=cohort['frozen_staging_state']
        for row in state['transferred']:
            folder=BASE/'round11'/name/str(row['episode_id'])
            for member,digest in row['hashes'].items():
                path=(folder/member).resolve()
                if not path.is_relative_to(folder.resolve()) or sha(path)!=digest:
                    raise RuntimeError('A cutoff-bound public training input changed:'+str(path))
        results.append((name,state))
    return results
'''+source[end:]
        anchor='all_predeclared_outcomes_accounted=True,successful_action_demonstrations=False,'
        replacement="all_original_collection_attempts_complete=False,resource_cutoff_explicit=True,\n                deferred_training_ids=read(PHASE/'DATA_CUTOFF_20261102.json')['deferred_training_ids'],\n                successful_action_demonstrations=False,"
        assert source.count(anchor)==1
        source=source.replace(anchor,replacement,1)
        anchor="cohorts=[state for _,state in outcomes],census=census,counts_preserved=dict(grounding=5000,H1=100,H5=100),"
        replacement="cohorts=[state for _,state in outcomes],census=census,\n        data_cutoff_sha256=sha(PHASE/'DATA_CUTOFF_20261102.json'),\n        deferred_acquisition_is_not_a_training_gate=True,\n        original_RGB_event_labels_preserved=True,\n        counts_preserved=dict(grounding=5000,H1=100,H5=100),"
        assert source.count(anchor)==1
        source=source.replace(anchor,replacement,1)
        new=T+'/phase-H10/finalize_h10_rgb_phase_v2_cutoff.py'
        compile(source,new,'exec')
        with s.open(new,'w') as stream:stream.write(source)
        code=r'''from pathlib import Path
import hashlib,json,os,signal,subprocess,time
B=Path('/opt/qawm-contact');T=Path(%r);D=T/'phase-H10'
if (D/'READY.json').exists() or (D/'data').exists():raise RuntimeError('An actual frozen/building H10 dataset must not be replaced')
p=Path('/proc/493650/cmdline')
if not p.exists() or str(D/'finalize_h10_rgb_phase.py') not in [v.decode() for v in p.read_bytes().split(b'\0') if v]:
 raise RuntimeError('Expected waiting old H10 finalizer changed')
old_status=json.loads((D/'STATUS.json').read_text())
if old_status['phase']!='waiting_all_fixed_TRAIN_outcomes':raise RuntimeError('Original H10 finalization is already doing data work')
cohorts=[];deferred=[];admitted=[];now=time.time()
for name,expected in [('release-rgb-data-v1',set(range(2026111901,2026111913))),('contact-motion-rgb-data-v1',set(range(2026112001,2026112005)))]:
 status_path=B/'round11'/name/'STAGING_STATUS.json';state=json.loads(status_path.read_text())
 included={int(v['episode_id']) for v in state['transferred']};failed={int(v['seed']) for v in state['preserved_failures']}
 if not included.issubset(expected) or not failed.issubset(expected):raise RuntimeError('Unexpected TRAIN IDs at resource cutoff')
 delayed=sorted(expected-included-failed);deferred+=delayed;admitted+=sorted(included)
 cohorts.append(dict(name=name,frozen_staging_state=state,source_staging_status_sha256=hashlib.sha256(status_path.read_bytes()).hexdigest(),
  included_ids=sorted(included),failed_attempts_preserved=sorted(failed),deferred_ids=delayed))
if not {2026112001,2026111902,2026111903,2026111904}.issubset(admitted):raise RuntimeError('Verified new H10 windows are absent')
cutoff=dict(schema='qawm-resource-driven-H10-data-cutoff-v1',epoch=now,reason='Direct user priority: advance complete formal mainline without waiting optional acquisition',
 cohorts=cohorts,deferred_training_ids=deferred,new_admitted_training_ids=sorted(admitted),
 selection='All already transferred checked public TRAIN episodes; no selection by task success, fitted accuracy or held-out result',
 original_failed_attempts_retained=True,all_original_cohort_attempts_complete=False,
 deferred_data_is_never_silently_merged=True,same_dataset_for_all_current_M0_A2_H10_comparisons=True,
 original_grounding_H1_H5_and_full_H10_update_budgets_unchanged=True,
 direct_positive_label_expansion_applied=False,simulator_training_labels_added=False)
(D/'DATA_CUTOFF_20261102.json').write_text(json.dumps(cutoff,indent=2)+'\n')
os.kill(493650,signal.SIGTERM)
end=time.time()+10
while p.exists() and time.time()<end:time.sleep(.2)
child=subprocess.Popen([str(B/'envs/train/bin/python'),'-u',%r],stdout=(D/'finalizer-v2.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(2)
if child.poll() is not None:raise RuntimeError('Cutoff H10 finalizer exited during launch')
record=dict(phase='building_frozen_available_H10_data',pid=child.pid,previous_waiting_finalizer=493650,
 new_admitted_training_ids=sorted(admitted),deferred_training_ids=deferred,
 finalizer_source_sha256=%r,cutoff_sha256=hashlib.sha256((D/'DATA_CUTOFF_20261102.json').read_bytes()).hexdigest(),epoch=time.time())
(D/'DEPLOYMENT_V2_CUTOFF.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
''' % (T,new,hashlib.sha256(source.encode()).hexdigest())
        result=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
        (HERE/'H10_DATA_CUTOFF_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result))
    finally:s.close();c.close()


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
