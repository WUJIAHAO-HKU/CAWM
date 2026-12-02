"""Prepare the shared H10 boundary while unchanged H5 training continues."""
import hashlib
import json
from pathlib import Path
import shlex
import sys

from transfer_public_targets import connection, mkdir
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
B='/opt/qawm-contact'
T=B+'/round11/matched-contact-campaign-v5-visual-reference'
D=T+'/phase-H10'


def main():
    c=connection('10.103.9.37',50791)
    s=c.open_sftp()
    try:
        mkdir(s,D+'/entry')
        trainer=s.open(T+'/source/train_full_joint.py').read().decode()
        original='                from visual_resume_amendment import validate'
        replacement="                sys.path.insert(0,str(Path(__file__).resolve().parent))\n                from h10_resume_amendment import validate"
        if trainer.count(original)!=1:
            raise ValueError('Unexpected original resume validator import')
        trainer=trainer.replace(original,replacement,1)
        files={'entry/train_full_joint.py':trainer.encode()}
        for name in ['h10_resume_amendment.py','bind_h10_phase_parent.py','finalize_h10_rgb_phase.py']:
            files[('entry/' if name=='h10_resume_amendment.py' else '')+name]=(HERE/name).read_bytes()
        hashes={}
        for name,raw in files.items():
            compile(raw,name,'exec')
            with s.open(D+'/'+name,'wb') as stream:
                stream.write(raw)
            hashes[name]=hashlib.sha256(raw).hexdigest()
        record=dict(schema='matched-H10-phase-preparation-v1',files=hashes,
            original_neural_library=T+'/source',original_H5_dataset_mutated=False,
            same_expanded_H10_data_for_M0_A2=True,full_H10_updates=100,effective_batch=4)
        with s.open(D+'/DEPLOYMENT.json','w') as stream:
            stream.write(json.dumps(record,indent=2)+'\n')
        check=r'''from pathlib import Path
import hashlib,json,subprocess,time,sys
D=Path(%r);B=Path(%r)
for p in [D/'entry/train_full_joint.py',D/'entry/h10_resume_amendment.py',D/'bind_h10_phase_parent.py',D/'finalize_h10_rgb_phase.py']:
 compile(p.read_bytes(),str(p),'exec')
sys.path.insert(0,str(D/'entry'))
import h10_resume_amendment as v
# Reject a phase bypass before any checkpoint or training state is mutated.
bad=D/'rejection-test-contract.json'
bad.write_text(json.dumps({'parent':{},'schema':'qawm-matched-expanded-H10-parent-v1'}))
try:
 try:v.validate(bad,{'training_protocol':{},'resume':{'phase_key':'H1'}},'missing',{},(),'H10')
 except ValueError:pass
 else:raise AssertionError('An incomplete predecessor phase was admitted')
finally:bad.unlink()
child=subprocess.Popen([str(B/'envs/train/bin/python'),'-u',str(D/'finalize_h10_rgb_phase.py')],stdout=(D/'finalizer.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(2)
if child.poll() is not None:raise RuntimeError('H10 finalizer did not remain alive')
print(json.dumps(dict(pid=child.pid,phase='awaiting_fixed_cohort_outcomes',files=%r)))
''' % (D,B,hashes)
        result=json.loads(execute(c,B+'/envs/train/bin/python -c '+shlex.quote(check)))
        (HERE/'MATCHED_H10_PHASE_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result))
    finally:
        s.close();c.close()


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
