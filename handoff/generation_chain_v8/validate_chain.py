from pathlib import Path
import argparse,json,hashlib
import numpy as np
from lineage import canonical,sha,unpack_record
def validate(root):
    root=Path(root);events=[json.loads(x) for x in (root/'events.jsonl').read_text(encoding='utf8').splitlines()]
    previous='0'*64;known={};decisions={};steps=[];last_loaded=None;result=None
    for i,row in enumerate(events):
        assert row['sequence']==i and row['previous_sha256']==previous
        content={k:v for k,v in row.items() if k!='sha256'};assert hashlib.sha256(canonical(content)).hexdigest()==row['sha256']
        assert all(p in known for p in row['parents'])
        if row['payload']:assert sha(root/row['payload']['path'])==row['payload']['sha256']
        data=unpack_record(root,row)
        if row['kind']=='loaded_model':last_loaded=data
        if row['kind']=='policy_decision':decisions[row['event_id']]=data
        if row['kind']=='environment_transition':
            assert len(row['parents'])==1 and row['parents'][0] in decisions
            assert np.array_equal(np.asarray(data['executed_action']),np.asarray(decisions[row['parents'][0]]['action']))
            steps.append(row['control'])
        if row['kind']=='run_end':
            result=data['result'];assert not last_loaded or data['final_parameter_digest']==last_loaded['parameter_digest']
        known[row['event_id']]=row;previous=row['sha256']
    assert len(steps)==len(set(steps))
    summary=dict(hash_chain_valid=True,events=len(events),executed_controls=len(steps),decisions=len(decisions),
      has_checkpoint_binding=last_loaded is not None,sealed=result is not None,
      completed_evaluation=bool(result and result.get('completed_evaluation')),result=result,
      status='PASS',scope='logged generation and execution linkage; not a claim about model performance')
    (root/'CHAIN_VALIDATION.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8');return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();print(json.dumps(validate(a.run),ensure_ascii=False,indent=2))
