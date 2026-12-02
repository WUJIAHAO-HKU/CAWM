"""Freeze and transfer the completed teacher, then queue actual native actions."""
import hashlib
import json
from pathlib import Path
import posixpath
import shlex
import time

from transfer_public_targets import connection, mkdir, read

HERE=Path(__file__).resolve().parent
A='/opt/qawm-contact/round11/matched-contact-campaign-v3'
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
STATE=HERE/'COMPLETED_NATIVE_TRANSFER_STATUS.json'


def save(**values):
    values.update(epoch=time.time());STATE.write_text(json.dumps(values,indent=2),encoding='utf-8')


def copy(source,target,left,right):
    mkdir(target,posixpath.dirname(right));digest=hashlib.sha256()
    with source.open(left,'rb') as inp,target.open(right+'.pending','wb') as out:
        out.set_pipelined(True)
        while True:
            chunk=inp.read(1024*1024)
            if not chunk:break
            digest.update(chunk);out.write(chunk)
    target.posix_rename(right+'.pending',right)
    return digest.hexdigest()


def execute(client,command,timeout=120):
    channel=client.get_transport().open_session(timeout=timeout)
    channel.settimeout(timeout)
    channel.set_combine_stderr(True)
    channel.exec_command(command)
    with channel.makefile('rb') as output:
        message=output.read().decode(errors='replace')
    code=channel.recv_exit_status();channel.close()
    if code:raise RuntimeError(message[-4000:])
    return message


def main():
    deadline=time.time()+7*86400
    while time.time()<deadline:
        a=d=None
        try:
            a=connection('10.103.9.37',50791);s=a.open_sftp()
            try:status=read(s,A+'/runs/M0/seed0/H10/status.json')
            except IOError:status={}
            if not status.get('complete'):
                save(phase='awaiting_actual_complete_M0',QAT_owner='A100 matched campaign owner',formal_SR=None)
            else:
                d=connection('219.223.181.7',25118);t=d.open_sftp();destination=R+'/matched-M0-transfer-v3'
                manifest=read(s,A+'/source/source-manifest.json')
                for name in list(manifest['files'])+['source-manifest.json']:
                    if posixpath.basename(name)!=name:raise RuntimeError('Unexpected source member')
                    digest=copy(s,t,A+'/source/'+name,destination+'/source/'+name)
                    if name!='source-manifest.json' and digest!=manifest['files'][name]:raise RuntimeError('Source digest mismatch')
                checkpoint_digest=copy(s,t,A+'/runs/M0/seed0/H10/checkpoint.pt',destination+'/checkpoint.pt')
                if checkpoint_digest!=status['checkpoint_sha256']:raise RuntimeError('Completed checkpoint digest mismatch')
                ready=read(s,A+'/READY.json')
                export=dict(phase='actually_completed_M0',checkpoint_sha256=checkpoint_digest,
                            source_manifest_sha256=ready['source_manifest_sha256'],training_bindings=ready['bindings'],
                            phase_updates=status['phase_updates'],training_seed=0,selected_before_native_outcomes=True)
                with t.open(destination+'/EXPORT.json','w') as f:f.write(json.dumps(export,indent=2))
                for name in ('bind_completed_native.py','queue_completed_native.py','return_scale_mppi.py',
                             'fused_inference_qps.py','exact_contact_fixedpoint.py','exact_repair_exit.py'):
                    with (HERE/name).open('rb') as f,t.open(R+'/operations/'+name,'wb') as out:out.write(f.read())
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
"$QAWM_NATIVE_PYTHON" "$O/bind_completed_native.py"
exec "$QAWM_NATIVE_PYTHON" -u "$O/queue_completed_native.py"
'''
                with t.open(R+'/operations/run_completed_native.sh','w') as f:f.write(launcher)
                command='nohup bash '+shlex.quote(R+'/operations/run_completed_native.sh')+' > '+shlex.quote(R+'/operations/completed-native-owner.log')+' 2>&1 < /dev/null &'
                execute(d,command)
                save(phase='completed_checkpoint_transferred_and_native_owner_launched',export=export,formal_SR=None)
                return
        except RuntimeError as error:
            save(phase='failed_validation',error=repr(error));raise
        except Exception as error:save(phase='retrying_SSH_connection',error=repr(error))
        finally:
            if a:a.close()
            if d:d.close()
        time.sleep(30)
    save(phase='teacher_wait_deadline_reached',formal_SR=None)


if __name__=='__main__':main()
