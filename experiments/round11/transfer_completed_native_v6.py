"""Automatically transfer only the actually completed contact-rich teacher."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import time

from transfer_public_targets import connection,mkdir,read
from transfer_completed_native import copy,execute

HERE=Path(__file__).resolve().parent
A='/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference'
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
STATE=HERE/'COMPLETED_NATIVE_V6_TRANSFER_STATUS.json'
SOURCE_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def save(**values):
    values.update(epoch=time.time(),pid=os.getpid(),watcher_source_sha256=SOURCE_SHA)
    temporary=STATE.with_suffix('.tmp');temporary.write_text(json.dumps(values,indent=2),encoding='utf-8');temporary.replace(STATE)


def copy_source(s,t,left,right):
    manifest=read(s,left+'/source-manifest.json')
    result=None
    for name in list(manifest['files'])+['source-manifest.json']:
        if Path(name).name!=name:raise RuntimeError('Expected flat frozen source')
        digest=copy(s,t,left+'/'+name,right+'/'+name)
        if name!='source-manifest.json' and digest!=manifest['files'][name]:
            raise RuntimeError('Transferred source digest mismatch:'+name)
        if name=='source-manifest.json':result=digest
    return result


def main():
    deadline=time.time()+14*86400
    while time.time()<deadline:
        a=d=None
        try:
            a=connection('10.103.9.37',50791);s=a.open_sftp()
            try:status=read(s,A+'/runs/M0/seed0/H10/status.json')
            except IOError:status={}
            if not status.get('complete'):
                save(phase='awaiting_complete_contact_rich_M0',formal_SR=None)
            else:
                expected=dict(grounding=5000,H1=100,H5=100,H10=100)
                if status['phase_updates']!=expected:raise RuntimeError('Teacher budget differs from frozen recipe')
                d=connection('219.223.181.7',25118);t=d.open_sftp()
                destination=R+'/matched-M0-transfer-v6'
                neural_sha=copy_source(s,t,A+'/source',destination+'/source')
                runtime=read(s,A+'/campaign/runtime-binding-v7.json')
                runtime_sha=copy_source(s,t,runtime['path'],destination+'/runtime')
                if runtime_sha!=runtime['sha256']:raise RuntimeError('Teacher runtime binding changed')
                cp_sha=copy(s,t,A+'/runs/M0/seed0/H10/checkpoint.pt',destination+'/checkpoint.pt')
                if cp_sha!=status['checkpoint_sha256']:raise RuntimeError('Teacher checkpoint changed')
                campaigns=read(s,A+'/campaign/contract-manifest.json')
                for name in list(campaigns['files'])+['contract-manifest.json']:
                    if Path(name).name!=name:raise RuntimeError('Unsafe campaign member')
                    digest=copy(s,t,A+'/campaign/'+name,destination+'/campaign/'+name)
                    if name!='contract-manifest.json' and digest!=campaigns['files'][name]:raise RuntimeError('Campaign file changed:'+name)
                condition=read(s,runtime['path']+'/source-manifest.json')['full_condition_sha256']
                ready=read(s,A+'/READY.json')
                export=dict(phase='actual_completed_contact_rich_M0',checkpoint_sha256=cp_sha,
                    source_manifest_sha256=neural_sha,runtime_manifest_sha256=runtime_sha,
                    native_condition_sha256=condition,training_bindings=ready['bindings'],
                    phase_updates=status['phase_updates'],training_seed=0,selected_before_native_outcomes=True,
                    qualification='Training budget completion; native development and independent evaluation are separate')
                with t.open(destination+'/EXPORT.json','w') as f:f.write(json.dumps(export,indent=2))
                helpers={'bind_completed_native_v6.py':'bind_completed_native_v6.py',
                    'bind_completed_native.py':'completed_native_binding_template_v3.py',
                    **{name:name for name in ['return_scale_mppi.py','fused_inference_qps.py','exact_contact_fixedpoint.py','exact_repair_exit.py','fused_velocity_checked.py','exact_geometry_execution.py','first_plan_executor_agreement.py','coupled_friction_completion_candidate.py','normal_projection_history_candidate.py','consistent_residual_certificate_candidate.py','joint_velocity_boundary_candidate.py','joint_contact_velocity_candidate.py']}}
                for left,right in helpers.items():
                    with (HERE/left).open('rb') as f,t.open(R+'/operations/'+right,'wb') as out:out.write(f.read())
                queue=(HERE/'queue_completed_native.py').read_text().replace('matched-M0-native-v3','matched-M0-native-v6').replace('timeout=43200','timeout=86400')
                with t.open(R+'/operations/queue_completed_native_v6.py','w') as f:f.write(queue)
                launcher='''#!/usr/bin/env bash
set -euo pipefail
P=/opt/data/private/qawm_assembly
O='''+shlex.quote(R+'/operations')+'''
cd "$P"
source scripts/local_runtime.sh
source scripts/activate_graphics.sh
export LD_LIBRARY_PATH="$P/Mini/training/graphics:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$O:$P:$P/Mini:$P/src"
export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES
export QAWM_NATIVE_PYTHON="$P/envs/isaac-glibc235/bin/python"
"$QAWM_NATIVE_PYTHON" "$O/bind_completed_native_v6.py"
exec "$QAWM_NATIVE_PYTHON" -u "$O/queue_completed_native_v6.py"
'''
                with t.open(R+'/operations/run_completed_native_v6.sh','w') as f:f.write(launcher)
                execute(d,'nohup bash '+shlex.quote(R+'/operations/run_completed_native_v6.sh')+' > '+shlex.quote(R+'/operations/completed-native-v6-owner.log')+' 2>&1 < /dev/null &')
                save(phase='completed_teacher_transferred_and_native_owner_started',export=export,
                    development_budget=dict(H=5,K=16,I=1),formal_SR=None)
                return
        except RuntimeError as error:
            save(phase='failed_validation',error=repr(error));raise
        except Exception as error:
            save(phase='retrying_connection',error=repr(error))
        finally:
            if a:a.close()
            if d:d.close()
        time.sleep(30)
    save(phase='teacher_wait_deadline_reached',formal_SR=None)


if __name__=='__main__':main()
