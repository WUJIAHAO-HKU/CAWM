"""Preserve valid updates and reject/log a whole nonfinite-gradient batch."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
REMOTE=r"""
from pathlib import Path
import hashlib,json,os,shutil,signal,subprocess,time
N=Path('/opt/qawm-contact/round11/fixed10-grasp-repaired-v2');B=Path('/opt/qawm-contact')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
# Only stop the bounded instrumentation job launched by this task.
diag=N/'diagnostics/A3-nonfinite-v39';start=json.loads((diag/'EAGER_START.json').read_text())
pid=start['pid'];cmd=Path('/proc')/str(pid)/'cmdline'
if cmd.exists():
 assert b'anomaly_eager_resume.py' in cmd.read_bytes()
 os.kill(pid,signal.SIGTERM)
 for _ in range(20):
  if not cmd.exists():break
  time.sleep(.25)
 if cmd.exists():
  assert b'anomaly_eager_resume.py' in cmd.read_bytes();os.kill(pid,signal.SIGKILL)
(diag/'DIAGNOSTIC_STOPPED_FOR_TRAINING.json').write_text(json.dumps(dict(pid=pid,epoch=time.time(),
 reason='CUDA-graph anomaly tracing was incompatible; eager tracing too slow for production. Preserve logs and resume valid full-model training with explicit rejected-batch accounting.'),indent=2))
import torch
torch.set_num_threads(1)
checkpoint=N/'runs/A3/H1/checkpoint.pt';parent=torch.load(checkpoint,map_location='cpu',weights_only=True)
assert parent['resume']['phase_updates']['H1']==6
old=N/'entry';new=N/'entry-finite-gradient-v40';shutil.copytree(old,new)
trainer=new/'train_full_joint.py';text=trainer.read_text()
anchor="                named=list(model.named_parameters());evidence={};before={n:p.detach().clone() for n,p in named}\n"
assert text.count(anchor)==1
guard='''                named=list(model.named_parameters())
                bad_gradients=[n for n,p in named if p.grad is not None and not bool(torch.isfinite(p.grad).all())]
                if bad_gradients:
                    # Reject the entire uncommitted effective batch. No NaN
                    # replacement, partial gradient update, or fake step count.
                    rejected+=1
                    status['numerical_rejections_this_block']=status.get('numerical_rejections_this_block',0)+1
                    log.write(json.dumps(dict(**info,numerical_rejected_update=True,
                        nonfinite_gradient_tensors=bad_gradients,optimizer_committed=False,
                        phase_updates_after=dict(counts),entire_effective_batch_discarded=True))+'\\n');log.flush()
                    optimizer.zero_grad(set_to_none=True);pending=0;pending_rows=[];screen_cache.clear()
                    checkpoint()
                    status.update(phase='nonfinite_batch_rejected_no_update',phase_updates=dict(counts),rejected_samples=rejected)
                    save_status()
                    if status['numerical_rejections_this_block']>=200:raise RuntimeError('Bounded nonfinite-batch rejection limit reached')
                    continue
                evidence={};before={n:p.detach().clone() for n,p in named}
'''
text=text.replace(anchor,guard)
anchor2="            all_active_learned_modules_trainable=True,raw_sample_count=len(samples),qualification_promoted=False)"
assert text.count(anchor2)==1
text=text.replace(anchor2,"            all_active_learned_modules_trainable=True,raw_sample_count=len(samples),qualification_promoted=False,\n            numerical_gradient_policy='Reject/log entire nonfinite-gradient effective batch before optimizer; no tensor replacement; unchanged finite-batch update; maximum200rejections per bounded block')")
compile(text,str(trainer),'exec');trainer.write_text(text)
validator=r'''from pathlib import Path
import hashlib,json
def validate(path,payload,resume_path,protocol,stable_keys,phase_key):
    amendment=json.loads(Path(path).read_text());previous=payload['training_protocol']
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    if amendment['schema']!='qawm-nonfinite-batch-rejection-resume-v40':raise ValueError('Wrong numerical amendment')
    if sha(resume_path)!=amendment['source_checkpoint_sha256']:raise ValueError('Wrong exact parent checkpoint')
    if previous['full_source_sha256']!=amendment['source_full_source_sha256']:raise ValueError('Wrong previous trainer source')
    if protocol['full_source_sha256']!=amendment['target_full_source_sha256']:raise ValueError('Wrong revised trainer source')
    if payload['resume']['phase_key']!=phase_key:raise ValueError('First numerical resume must preserve horizon')
    for key in stable_keys:
        if key!='full_source_sha256' and previous[key]!=protocol[key]:raise ValueError('Numerical amendment changed:'+key)
    if payload['resume']['pending'] or payload['resume']['pending_gradients']:raise ValueError('Only committed clean checkpoint may resume')
    return dict(amendment,path=str(path),prior_resume_amendment=previous.get('resume_amendment'),
        neural_model_or_physics_math_or_losses_or_optimizer_changed=False,
        rejected_gradient_batches_do_not_count_as_updates=True)
'''
compile(validator,'numerical-resume-validator-v40.py','exec');(new/'h10_resume_amendment.py').write_text(validator)
hashes={p.name:sha(p) for p in new.glob('*.py')};digest=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
amendment=dict(schema='qawm-nonfinite-batch-rejection-resume-v40',source_checkpoint=str(checkpoint),
 source_checkpoint_sha256=sha(checkpoint),source_full_source_sha256=parent['training_protocol']['full_source_sha256'],
 target_full_source_sha256=digest,variant='A3',source_counts=parent['resume']['phase_updates'],
 only_changed_training_behavior='A whole nonfinite-gradient effective batch is rejected and logged before optimizer; next sampler draw resumes; finite batches unchanged',
 losses_lr_batch_horizons_data_model_physics_unchanged=True,valid_updates_count_only=True,epoch=time.time())
amendment_path=N/'A3_NUMERICAL_RESUME_AMENDMENT_V40.json';amendment_path.write_text(json.dumps(amendment,indent=2)+'\n')
owner=(N/'remaining_corrected_training_owner_v31.py').read_text()
owner=owner.replace("str(D/'entry/train_full_joint.py')","str(D/'entry-finite-gradient-v40/train_full_joint.py')")
anchor3="    if current:command+=['--resume',current[2]]"
assert owner.count(anchor3)==1
owner=owner.replace(anchor3,"    if current:\n     command+=['--resume',current[2]]\n     previous=torch.load(current[2],map_location='cpu',weights_only=True)\n     if previous['training_protocol']['full_source_sha256']!="+repr(digest)+":command+=['--resume-amendment',str(D/'A3_NUMERICAL_RESUME_AMENDMENT_V40.json')]")
anchor4="    heldout_success_rate=None,curriculum=schedule,epoch=time.time())"
assert owner.count(anchor4)==1
owner=owner.replace(anchor4,"    heldout_success_rate=None,curriculum=schedule,epoch=time.time(),training_numerical_policy=payload['training_protocol'].get('numerical_gradient_policy'),training_entry_full_source_sha256=payload['training_protocol']['full_source_sha256'])")
ownerpath=N/'remaining_corrected_training_owner_v40.py';compile(owner,str(ownerpath),'exec');ownerpath.write_text(owner)
(N/'OWNER_GPU0_BEFORE_NUMERICAL_RESUME_V40.json').write_bytes((N/'OWNER_GPU0.json').read_bytes())
p=subprocess.Popen([str(B/'envs/train/bin/python'),'-u',str(ownerpath),'0'],env=dict(os.environ,PYTHONPATH=str(B/'source-v4-kernel5')+':'+str(B),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
 cwd=str(B),stdout=(N/'A3-corrected-v40.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
record=dict(schema='qawm-a3-finite-gradient-training-resume-v40',owner_pid=p.pid,epoch=time.time(),amendment=amendment,
 new_trainer=str(trainer),source_hashes=hashes,all_losses_and_modules_preserved=True,
 status='actual_full_objective_training_resumed; nonfinite_batches_rejected_not_counted',formal_SR=None)
(N/'A3_NUMERICAL_TRAINING_RESUME_V40.json').write_text(json.dumps(record,indent=2)+'\n')
doc=B/'source-v4-kernel5/Mini/doc';(doc/'a3_numerical_gradient_resume_v40_20261102.json').write_text(json.dumps(record,indent=2)+'\n')
with (doc/'past_experiment.md').open('a') as f:f.write('\n\n### 2026-11-02 A3 numerical recovery V40\nA3 stopped after6committed H1updates due nonfinite backward gradients. Full CUDA anomaly instrumentation conflicts with captured AD; eager instrumentation was stopped after preserving its logs. Resume the same clean checkpoint and sampler/optimizer with a versioned common numerical policy: discard and log a whole nonfinite-gradient effective batch, with no optimizer step or artificial counter, then draw the next batch. Finite-batch model, physical math, losses, LR, batch4,10episodes, and100/100/100budgets are unchanged. Numerical rejects must be reported; root singularity not claimed fixed. See a3_numerical_gradient_resume_v40_20261102.json.\n')
print(json.dumps(record))
"""
if __name__=='__main__':
 compile(REMOTE,'resume-a3-finite-gradient-v40.py','exec')
 c=connection('10.103.9.37',50791)
 try:
  v=json.loads(execute(c,'env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /opt/qawm-contact/envs/train/bin/python -c '+shlex.quote(REMOTE),timeout=40))
  (HERE/'A3_NUMERICAL_TRAINING_RESUME_V40.json').write_text(json.dumps(v,indent=2),encoding='utf8')
  print(json.dumps({k:v[k] for k in ['owner_pid','epoch','all_losses_and_modules_preserved','status','formal_SR']}))
 finally:c.close()
