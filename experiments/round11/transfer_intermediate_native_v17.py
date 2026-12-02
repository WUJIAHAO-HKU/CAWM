"""Transfer the immutable verified H1=79 model and start one native dev trial."""
from pathlib import Path
import hashlib,json,shlex,os,time
from transfer_public_targets import connection,read,mkdir
from transfer_completed_native import copy,execute

HERE=Path(__file__).resolve().parent
A='/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference'
FROZEN='/opt/qawm-contact/round11/formal-M0-v16-progress-receipt-v1'
RELEASE='/opt/qawm-contact/round11/canonical-runtime-v16-inactive-cone-certificate'
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
STATE=HERE/'INTERMEDIATE_NATIVE_V17_TRANSFER_STATUS.json'
EXPECTED_CP='34e63cc00ee699a80f97d816443060e39d0186c7afc2ca987618731f93542f00'

def save(**values):
    values.update(epoch=time.time(),pid=os.getpid(),formal_SR=None)
    p=STATE.with_suffix('.tmp');p.write_text(json.dumps(values,indent=2));p.replace(STATE)

def copy_source(source,target,left,right):
    manifest=read(source,left+'/source-manifest.json')
    for name,digest in manifest['files'].items():
        if Path(name).name!=name:raise RuntimeError('Expected flat frozen source')
        if copy(source,target,left+'/'+name,right+'/'+name)!=digest:
            raise RuntimeError('Transferred source differs:'+name)
    return copy(source,target,left+'/source-manifest.json',right+'/source-manifest.json')

def main():
    a=d=None
    try:
        save(phase='connecting')
        a=connection('10.103.9.37',50791);s=a.open_sftp()
        proof=read(s,FROZEN+'/VERIFICATION.json')
        if (proof['phase_updates']!=dict(grounding=5000,H1=79,H5=0,H10=0)
            or proof['checkpoint_sha256']!=EXPECTED_CP or not proof['all18_groups_finite_nonzero_and_changed']):
            raise RuntimeError('Frozen full-model continuation proof differs')
        d=connection('219.223.181.7',25118);t=d.open_sftp()
        destination=R+'/intermediate-M0-transfer-v17'
        neural=copy_source(s,t,A+'/source',destination+'/source')
        runtime=read(s,A+'/campaign/runtime-binding-v7.json')
        runtime_sha=copy_source(s,t,runtime['path'],destination+'/runtime')
        if runtime_sha!=runtime['sha256']:raise RuntimeError('Runtime binding changed')
        cp=copy(s,t,FROZEN+'/checkpoint.pt',destination+'/checkpoint.pt')
        if cp!=EXPECTED_CP:raise RuntimeError('Intermediate checkpoint changed')
        campaign=read(s,A+'/campaign/contract-manifest.json')
        for name in list(campaign['files'])+['contract-manifest.json']:
            if Path(name).name!=name:raise RuntimeError('Unsafe campaign member')
            digest=copy(s,t,A+'/campaign/'+name,destination+'/campaign/'+name)
            if name!='contract-manifest.json' and digest!=campaign['files'][name]:raise RuntimeError('Campaign changed')
        condition=read(s,runtime['path']+'/source-manifest.json')['full_condition_sha256']
        export=dict(phase='frozen_intermediate_full_architecture_development',checkpoint_sha256=cp,
            source_manifest_sha256=neural,runtime_manifest_sha256=runtime_sha,native_condition_sha256=condition,
            phase_updates=proof['phase_updates'],proof=proof,selected_before_this_native_outcome=True,
            full_training_curriculum_completed=False,formal_SR=None)
        with t.open(destination+'/EXPORT.json','w') as stream:stream.write(json.dumps(export,indent=2))
        helpers=['bind_completed_native.py','bind_completed_native_v6.py','bind_intermediate_native_v17.py',
            'return_scale_mppi.py','fused_inference_qps.py','exact_contact_fixedpoint.py','exact_repair_exit.py',
            'fused_velocity_checked.py','exact_geometry_execution.py','first_plan_executor_agreement.py',
            'coupled_friction_completion_candidate.py','normal_projection_history_candidate.py',
            'consistent_residual_certificate_candidate.py','joint_velocity_boundary_candidate.py','joint_contact_velocity_candidate.py']
        release=read(s,RELEASE+'/source-manifest.json')['files']
        for name in helpers:
            data=(HERE/name).read_bytes()
            if name in release and hashlib.sha256(data).hexdigest()!=release[name]:
                raise RuntimeError('Local physical helper differs from frozen teacher:'+name)
            with t.open(R+'/operations/'+name,'wb') as out:out.write(data)
        queue=(HERE/'queue_completed_native.py').read_text().replace('matched-M0-native-v3','intermediate-M0-native-v17')
        queue=queue.replace("phase='complete_M0_native_closed_loop_running'","phase='intermediate_full_model_native_closed_loop_running'")
        queue=queue.replace('timeout=43200','timeout=86400')
        with t.open(R+'/operations/queue_intermediate_native_v17.py','w') as stream:stream.write(queue)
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
"$QAWM_NATIVE_PYTHON" "$O/bind_intermediate_native_v17.py"
exec "$QAWM_NATIVE_PYTHON" -u "$O/queue_intermediate_native_v17.py"
'''
        with t.open(R+'/operations/run_intermediate_native_v17.sh','w') as stream:stream.write(launcher)
        command='nohup bash '+shlex.quote(R+'/operations/run_intermediate_native_v17.sh')+' > '+shlex.quote(R+'/operations/intermediate-native-v17-owner.log')+' 2>&1 < /dev/null &'
        execute(d,command)
        save(phase='frozen_intermediate_transferred_and_owner_started',export=export,
             development_budget=dict(H=5,K=16,I=1),native_owner_log=R+'/operations/intermediate-native-v17-owner.log')
    except BaseException as error:
        save(phase='failed',error=repr(error));raise
    finally:
        if a:a.close()
        if d:d.close()

if __name__=='__main__':main()
