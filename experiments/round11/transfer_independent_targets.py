"""Stream separately reserved evaluation data; it is never training-authorized."""
import json
from pathlib import Path
import posixpath
import time
import transfer_public_targets as common

SOURCE=common.SOURCE+'/independent-margin2-cohort-v1'
DEST='/opt/qawm-contact/round11/independent-data-margin2-v1'
SEEDS=[*range(2026111501,2026111505),*range(2026111601,2026111609)]
STATE=Path(__file__).with_name('INDEPENDENT_DATA_TRANSFER_STATUS.json')
# The shared copy routine checks both absolute path prefixes.
common.DEST=DEST


def main():
    pending=set(SEEDS);done=[];failed=[];deadline=time.time()+18*3600
    while pending and time.time()<deadline:
        a=b=None
        try:
            a=common.connection('219.223.181.7',25118);b=common.connection('10.103.9.37',50791)
            s=a.open_sftp();t=b.open_sftp()
            for seed in sorted(pending):
                root=SOURCE+'/targets/'+str(seed)
                try:ready=common.read(s,root+'/EVALUATION_TARGETS_READY.json')
                except IOError:
                    try:
                        state=common.read(s,SOURCE+'/attempts/'+str(seed)+'/STATUS.json')
                        if state.get('status') in ('error','QA_stopped') and state.get('safe_transitions',0)<4:
                            failed.append(dict(seed=seed,status=state['status'],reason=state.get('error',state.get('failure')),
                                               assigned_denominator_retained=True));pending.remove(seed)
                    except IOError:pass
                    continue
                shard=posixpath.normpath(ready['public_evaluation_shard'])
                dm=common.read(s,posixpath.dirname(shard)+'/manifest.json')
                if dm.get('training_authorized') is not False:raise RuntimeError('Evaluation data unexpectedly training-authorized')
                if dm['episodes'][0]['split'] not in ('validation','prediction_test'):raise RuntimeError('Reserved role mismatch')
                fm=common.read(s,root+'/manifest.json');out=DEST+'/'+str(seed)
                common.copy(s,t,posixpath.dirname(shard)+'/manifest.json',out+'/dataset/manifest.json')
                common.copy(s,t,shard,out+'/dataset/'+common.safe_name(dm['episodes'][0]['shard']))
                common.copy(s,t,root+'/manifest.json',out+'/targets/manifest.json')
                for entry in fm['episodes']:
                    for key in ['shard','measurement_cache','report']:
                        name=common.safe_name(entry[key]);common.copy(s,t,root+'/'+name,out+'/targets/'+name)
                for name in ['visual-attachment.pt','scalar-rewards.pt','EVALUATION_TARGETS_READY.json']:
                    common.copy(s,t,root+'/'+name,out+'/targets/'+name)
                with t.open(out+'/TERMINAL.json','w') as f:
                    f.write(json.dumps(dict(phase='reserved_public_evaluation_transferred',seed=seed,
                        training_authorized=False,private_diagnostics_copied=False)))
                done.append(seed);pending.remove(seed)
            s.close();t.close()
            STATE.write_text(json.dumps(dict(phase='running' if pending else 'complete',pending=sorted(pending),
                transferred=done,failed_assigned_attempts=failed,training_authorized=False,epoch=time.time()),indent=2),encoding='utf-8')
        except RuntimeError as error:
            STATE.write_text(json.dumps(dict(phase='failed_validation',error=repr(error),epoch=time.time())),encoding='utf-8');raise
        except Exception as error:
            STATE.write_text(json.dumps(dict(phase='retrying_connection',error=repr(error),pending=sorted(pending),epoch=time.time())),encoding='utf-8')
        finally:
            if a:a.close()
            if b:b.close()
        if pending:time.sleep(20)
    if pending:
        STATE.write_text(json.dumps(dict(phase='acquisition_deadline_reached',pending=sorted(pending),transferred=done,epoch=time.time())),encoding='utf-8')


if __name__=='__main__':main()
