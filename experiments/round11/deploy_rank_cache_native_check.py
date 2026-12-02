"""Prepare a bounded full-MPPI check behind the native training-data cohort."""
import hashlib
import json
from pathlib import Path
import shlex
import sys

from transfer_public_targets import connection,mkdir,read
from transfer_completed_native import copy,execute

HERE=Path(__file__).resolve().parent
B='/opt/qawm-contact'
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/normal-rank-cache-v1'


def main():
    a=connection('10.103.9.37',50791);d=connection('219.223.181.7',25118)
    s,t=a.open_sftp(),d.open_sftp()
    try:
        try:t.stat(D)
        except IOError:pass
        else:raise RuntimeError('Do not overwrite a numerical-check attempt')
        mkdir(t,D)
        files={}
        for name in ['normal_rank_cache_candidate.py','check_rank_cache_full_mppi.py','queue_rank_cache_after_collection.py',
                     'return_scale_mppi.py','first_plan_executor_agreement.py']:
            raw=(HERE/name).read_bytes();compile(raw,name,'exec')
            with t.open(D+'/'+name,'wb') as stream:stream.write(raw)
            files[name]=hashlib.sha256(raw).hexdigest()
        backend=B+'/round11/canonical-runtime-v18-stable-RGB-contact-likelihood'
        for name in ['coupled_friction_completion_candidate.py','normal_projection_history_candidate.py',
                     'consistent_residual_certificate_candidate.py','joint_velocity_boundary_candidate.py','joint_contact_velocity_candidate.py']:
            files[name]=copy(s,t,backend+'/'+name,D+'/'+name)
        files['CPU_PROOF.json']=copy(s,t,B+'/round11/normal-rank-cache-v1/source/CPU_PROOF.json',D+'/CPU_PROOF.json')
        manifest=dict(schema='qawm-detached-normal-rank-reuse-source-v1',files=files,
                      physical_constraints_and_neural_architecture_unchanged=True)
        raw=json.dumps(manifest,indent=2).encode()
        with t.open(D+'/SOURCE_MANIFEST.json','wb') as stream:stream.write(raw)
        source_sha=hashlib.sha256(raw).hexdigest()
        plan_path=R+'/intermediate-M0-native-v19-exact-projection/plan.json'
        plan=read(t,plan_path)
        observation_sha=copy(s,t,B+'/round11/development-native-v19-replay-v1/observations/public-observation-000.pt',D+'/public-observation-000.pt')
        normal_source=R+'/normal-projection-graph-candidate-v6-import-context/source'
        inputs=dict(plan=dict(path=plan_path,sha256=hashlib.sha256(t.open(plan_path).read()).hexdigest()),
            observation=dict(path=D+'/public-observation-000.pt',sha256=observation_sha),
            own_source_manifest=dict(path=D+'/SOURCE_MANIFEST.json',sha256=source_sha))
        for key in ['model_source','runtime','framework']:
            inputs[key]=dict(path=plan[key]['path']+'/source-manifest.json',sha256=plan[key]['sha256'])
        inputs['checkpoint']=plan['checkpoint'];inputs['planner']=plan['planner']
        inputs['normal_graph_source']=dict(path=normal_source+'/SOURCE_MANIFEST.json',
            sha256=hashlib.sha256(t.open(normal_source+'/SOURCE_MANIFEST.json').read()).hexdigest())
        with t.open(D+'/BINDINGS.json','w') as stream:
            stream.write(json.dumps(dict(inputs=inputs,normal_graph_source=normal_source,
                scope='Engineering equality/dispatch check; no SDK or action execution'),indent=2)+'\n')
        launcher='''#!/usr/bin/env bash
set -euo pipefail
P=/opt/data/private/qawm_assembly
cd "$P"
source scripts/local_runtime.sh
export LD_LIBRARY_PATH="$P/Mini/training/graphics:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$P:$P/Mini:$P/src"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec "$P/envs/isaac-glibc235/bin/python" -u '''+shlex.quote(D+'/queue_rank_cache_after_collection.py')+'\n'
        with t.open(D+'/run-queue.sh','w') as stream:stream.write(launcher)
        command="from pathlib import Path;import subprocess,json,time;d=Path("+repr(D)+");c=subprocess.Popen(['bash',str(d/'run-queue.sh')],stdout=(d/'queue.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);time.sleep(2);assert c.poll() is None;print(json.dumps(dict(pid=c.pid,phase='waiting_for_training_data_collection',source_manifest_sha256="+repr(source_sha)+")))"
        result=json.loads(execute(d,'python3 -c '+shlex.quote(command)))
        (HERE/'RANK_CACHE_NATIVE_CHECK_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result))
    finally:
        s.close();t.close();a.close();d.close()


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
