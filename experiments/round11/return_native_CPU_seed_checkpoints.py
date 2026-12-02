"""Return actual completed native CPU seeds to the A100 canonical run paths."""
from pathlib import Path
import hashlib,json,shlex,time,traceback
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
N='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/native-CPU-grounding-offload-v1'
T='/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference'
DONE=HERE/'NATIVE_CPU_RETURN_STATUS.json'

def main():
    returned=[];deadline=time.time()+48*3600
    while time.time()<deadline and len(returned)<4:
        native=a100=None;s=d=None
        try:
            native=connection('219.223.181.7',25118);s=native.open_sftp()
            with s.open(N+'/STATUS.json') as f:state=json.loads(f.read().decode())
            if state['phase']=='failed':
                try:
                    with s.open(N+'/PRIORITY_M0_RESTART_TRIAL_DEFERRAL.json') as f:priority=json.loads(f.read().decode())['trial']
                    if not priority.startswith(N.rsplit('/',1)[0]+'/'):raise KeyError('Unexpected priority root')
                    with s.open(priority+'/COORDINATOR.json') as f:coordinator=json.loads(f.read().decode())
                    with s.open('/proc/'+str(coordinator['pid'])+'/cmdline','rb') as f:args=f.read().split(b'\0')
                    deferred=(priority+'/coordinate_bounded_restart_trial.py').encode() in args
                except (IOError,KeyError):deferred=False
                if deferred:
                    state=dict(state,phase='deferred_for_actual_live_Task2_restart_trial',completed=[])
                else:raise RuntimeError('Native CPU owner failed:'+str(state.get('error')))
            for row in state.get('completed',[]):
                key=(row['variant'],row['seed'])
                if list(key) in returned:continue
                assert row['actual_counts']==dict(grounding=5000,H1=0,H5=0,H10=0)
                if a100 is None:a100=connection('10.103.9.37',50791);d=a100.open_sftp()
                out=T+'/runs/'+key[0]+'/seed'+str(key[1])+'/grounding'
                with s.open(N+'/FILES.json') as f:files=json.loads(f.read().decode())['files']
                parent=next(v for v in files if v['path']==out+'/checkpoint.pt')
                code=r'''from pathlib import Path
import hashlib,json,shutil
out=Path(%r);expected=%r;new=%r;root=Path(%r)/'runs'
assert root.resolve() in out.resolve().parents
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:args=[x.decode() for x in p.read_bytes().split(b'\0') if x]
 except (OSError,UnicodeDecodeError):continue
 if str(out) in args and any(x.endswith('/train_full_joint.py') for x in args):raise RuntimeError('Seed still has a live A100 worker')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
receipt=out/'NATIVE_CPU_RETURN.json'
if receipt.exists() and json.loads(receipt.read_text())['checkpoint_sha256']==new:print('already_committed')
else:
 archive=out/'before-native-CPU-offload-v1';archive.mkdir(exist_ok=True)
 if not (archive/'checkpoint.pt').exists():
  assert sha(out/'checkpoint.pt')==expected
  for name in ['checkpoint.pt','protocol.json','status.json','training.jsonl']:shutil.copy2(out/name,archive/name)
 assert sha(archive/'checkpoint.pt')==expected
 assert sha(out/'checkpoint.pt') in [expected,new]
 print('original_source_parent_archived_and_output_quiescent')
'''%(out,parent['sha256'],row['checkpoint_sha256'],T)
                preflight=execute(a100,'python3 -c '+shlex.quote(code),timeout=30).strip()
                if preflight!='already_committed':
                    hashes={}
                    for name in ['checkpoint.pt','protocol.json','status.json','training.jsonl']:
                        digest=hashlib.sha256()
                        with s.open(out+'/'+name,'rb') as source,d.open(out+'/'+name+'.native-CPU.pending','wb') as target:
                            target.set_pipelined(True)
                            while True:
                                block=source.read(1024*1024)
                                if not block:break
                                target.write(block);digest.update(block)
                        hashes[name]=digest.hexdigest()
                        if name=='checkpoint.pt':assert hashes[name]==row['checkpoint_sha256']
                        d.posix_rename(out+'/'+name+'.native-CPU.pending',out+'/'+name)
                    code=r'''from pathlib import Path
import json,hashlib,torch,time
out=Path(%r);hashes=%r;expected=%r;variant=%r;seed=%r
for name,digest in hashes.items():assert hashlib.sha256((out/name).read_bytes()).hexdigest()==digest
p=torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=True)
assert p['resume']['phase_updates']==dict(grounding=5000,H1=0,H5=0,H10=0)
assert p['training_protocol']['variant_id']==variant and p['training_protocol']['seed']==seed
v=dict(phase='actual_completed_own_seed_grounding_returned',variant=variant,seed=seed,
 checkpoint_sha256=expected,actual_counts=p['resume']['phase_updates'],source='native_CPU_grounding_offload_v1',
 execution_torch='2.7.0+cu128',starting_execution_torch='2.7.1+cu128',one_step_numerical_equivalence_required=True,
 original_training_source_data_recipe_preserved=True,new_joint_updates=0,epoch=time.time())
(out/'NATIVE_CPU_RETURN.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''%(out,hashes,row['checkpoint_sha256'],key[0],key[1])
                    execute(a100,"env CUDA_VISIBLE_DEVICES='' /opt/qawm-contact/envs/train/bin/python -c "+shlex.quote(code),timeout=45)
                returned.append(list(key))
            DONE.write_text(json.dumps(dict(phase='all_returned' if len(returned)==4 else 'awaiting_real_own_seed_completions',
                returned=returned,native_phase=state['phase'],epoch=time.time(),new_joint_updates=0),indent=2),encoding='utf-8')
        except Exception as error:
            DONE.write_text(json.dumps(dict(phase='retrying_or_requires_native_failure_repair',error=repr(error),returned=returned,
                traceback=traceback.format_exc(),epoch=time.time()),indent=2),encoding='utf-8')
        finally:
            if s:s.close()
            if d:d.close()
            if native:native.close()
            if a100:a100.close()
        if len(returned)<4:time.sleep(30)

if __name__=='__main__':main()
