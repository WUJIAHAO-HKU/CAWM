"""Conditionally adopt qualified AD and update all dependent scheduling owners."""
from pathlib import Path
import hashlib,json,os,shlex,subprocess,sys,time,traceback
from transfer_public_targets import connection,mkdir,read
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
B='/opt/qawm-contact';D=B+'/round11/selected-adjoint-adoption-v19-r2'
QA=B+'/round11/selected-normal-adjoint-full-B4-v2'
STATE=HERE/'SELECTED_ADJOINT_ADOPTION_QUEUE.json'
def save(**v):
    v.update(pid=os.getpid(),epoch=time.time());p=STATE.with_suffix('.pending');p.write_text(json.dumps(v,indent=2),encoding='utf-8');p.replace(STATE)
def main():
    source=(HERE/'activate_selected_adjoint_v19_v2.py').read_bytes();expected=hashlib.sha256(source).hexdigest()
    deadline=time.time()+3*3600
    save(phase='waiting_actual_full_B4_H10_AD_qualification',activation_source_sha256=expected,backend_adopted=False)
    while time.time()<deadline:
        c=None;s=None
        try:
            c=connection('10.103.9.37',50791);s=c.open_sftp()
            owner=read(s,QA+'/OWNER.json')
            if owner.get('phase') in ['qualification_stopped']:
                save(phase='not_adopted_qualification_failed',actual_owner=owner,backend_adopted=False);return
            if owner.get('phase')!='qualification_complete_training_backend_unchanged' or not owner.get('scheduler_resumed'):
                save(phase='waiting_actual_full_B4_H10_AD_qualification',actual_owner=owner,backend_adopted=False)
            else:
                proof=read(s,QA+'/FULL_B4_ADMISSION.json')
                if proof.get('phase')!='qualified_for_adoption_review':
                    save(phase='not_adopted_numerical_comparison_rejected',actual_admission=proof,backend_adopted=False);return
                # The final owner status is written just before process exit.
                alive=execute(c,"python3 -c "+shlex.quote("from pathlib import Path;p=Path('/proc',%r,'cmdline');print(p.read_bytes().decode(errors='replace') if p.exists() else '')"%str(owner['pid']))).strip()
                if alive:continue
                try:s.stat(D)
                except IOError:mkdir(s,D)
                else:raise RuntimeError('Existing activation retained; inspect before repeating')
                with s.open(D+'/activate_selected_adjoint_v19_v2.py','wb') as f:f.write(source)
                with s.open(D+'/SOURCE_BINDING.json','w') as f:f.write(json.dumps(dict(source_sha256=expected,actual_full_B4_proof_sha256=hashlib.sha256(s.open(QA+'/FULL_B4_ADMISSION.json','rb').read()).hexdigest()),indent=2))
                # A fresh server process completes source staging and starts
                # verified owners; local watcher replacement follows only a
                # successful actual remote activation receipt.
                message=execute(c,"env CUDA_VISIBLE_DEVICES='' "+B+'/envs/train/bin/python '+shlex.quote(D+'/activate_selected_adjoint_v19_v2.py'),timeout=180)
                actual=read(s,D+'/ACTIVATION.json')
                if actual['phase']!='qualified_adjoint_owners_active':raise RuntimeError('Actual scheduler handoff not complete')
                save(phase='qualified_remote_backend_and_owners_active',activation=actual,backend_adopted=True)
                break
        except (OSError,EOFError) as error:
            save(phase='connection_retry_no_scientific_action',error=repr(error),backend_adopted=False)
        finally:
            if s is not None:s.close()
            if c is not None:c.close()
        time.sleep(20)
    else:raise TimeoutError('Bounded AD adoption wait expired; old scientific jobs retained')
    old=json.loads((HERE/'COMPLETED_NATIVE_V10_TRANSFER_STATUS.json').read_text(encoding='utf-8'))
    if old['phase'] not in ['awaiting_complete_contact_rich_M0','awaiting_actual_completed_teacher_worker_exit']:
        raise RuntimeError('Prior native watcher is no longer idle; inspect without interrupting transfer')
    pid=int(old['pid'])
    command=("[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new();"
        "$taskWatcher=Get-CimInstance Win32_Process -Filter 'ProcessId = "+str(pid)+"';"
        "if ($null -ne $taskWatcher) {if (-not $taskWatcher.CommandLine.Contains('transfer_completed_native_v10.py')) {throw 'Watcher PID changed'};"
        "Stop-Process -Id "+str(pid)+" -ErrorAction Stop;};")
    subprocess.run(['powershell','-NoProfile','-Command',command],creationflags=subprocess.CREATE_NO_WINDOW,check=True,timeout=25)
    child=subprocess.Popen([sys.executable,'-u',str(HERE/'transfer_completed_native_v11.py')],cwd=str(HERE),
        stdout=(HERE/'completed-native-v11-owner.stdout.log').open('ab'),stderr=(HERE/'completed-native-v11-owner.stderr.log').open('ab'),
        creationflags=subprocess.CREATE_NO_WINDOW)
    time.sleep(2)
    if child.poll() is not None:raise RuntimeError('v11 native watcher exited; remote training/QAT remain active, repair watcher')
    receipt=dict(phase='selected_adjoint_completed_teacher_handoff_active',pid=child.pid,previous_watcher_pid=pid,
        actual_remote_activation=actual,watcher_source_sha256=hashlib.sha256((HERE/'transfer_completed_native_v11.py').read_bytes()).hexdigest(),
        binder_source_sha256=hashlib.sha256((HERE/'bind_completed_native_v11.py').read_bytes()).hexdigest(),
        actual_complete_teacher_required=True,approximate_native_integration_promoted=False,formal_SR=None,epoch=time.time())
    (HERE/'COMPLETED_TEACHER_WATCHER_V11_DEPLOY.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    save(phase='qualified_backend_main_ablations_QAT_and_teacher_handoff_active',backend_adopted=True,activation=actual,teacher_handoff=receipt)
if __name__=='__main__':
    try:main()
    except BaseException as error:
        save(phase='adoption_attention_required',error=repr(error),traceback=traceback.format_exc());raise
