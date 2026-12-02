"""Fix metadata serialization before any registered QAT worker begins."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
REMOTE=r"""
from pathlib import Path
import hashlib,io,json,os,shutil,signal,subprocess,time
import torch
torch.set_num_threads(1)
Q=Path('/opt/qawm-contact/round11/fixed10-grasp-repaired-v2/QAT-fixed10-v44')
read=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
old=read(Q/'OWNER_STATUS.json')
assert old['phase']=='waiting_matching_ablation_completion_and_exclusive_GPU'
assert not (Q/'calibration/status.json').exists() and not (Q/'fit/status.json').exists()
pid=old['pid'];cmd=Path('/proc')/str(pid)/'cmdline'
assert cmd.exists() and b'fixed10_qat_owner_v44.py' in cmd.read_bytes()
os.kill(pid,signal.SIGTERM)
save(Q/'OWNER_BEFORE_METADATA_FIX_V49.json',old)
source=Q/'source-safe-metadata-v49';shutil.copytree(Q/'source',source)
p=source/'train_task_qat.py';s=p.read_text()
assert s.count('torch=torch.__version__,')==1
s=s.replace('torch=torch.__version__,','torch=str(torch.__version__),')
compile(s,str(p),'exec');p.write_text(s)
manifest=read(source/'source-manifest.json');manifest['files'][p.name]=sha(p);save(source/'source-manifest.json',manifest)
stream=io.BytesIO();torch.save(dict(torch=str(torch.__version__)),stream);stream.seek(0)
assert isinstance(torch.load(stream,weights_only=True)['torch'],str)
proof=read(Q/'CPU_PREFLIGHT.json');proof.update(QAT_source_manifest_sha256=sha(source/'source-manifest.json'),
 metadata_weights_only_roundtrip_passed=True,metadata_only_source_amendment=True,
 source_amendment=dict(parent_manifest_sha256=sha(Q/'source/source-manifest.json'),changed_file=p.name,
  change='Store hardware torch version as built-in str instead of TorchVersion subclass',
  training_math_or_weights_or_budgets_changed=False),epoch=time.time())
save(Q/'CPU_PREFLIGHT_SAFE_METADATA_V49.json',proof)
prepared=read(Q/'PREPARED.json');prepared.update(source=str(source),
 metadata_source_amendment=proof['source_amendment'],status='safe metadata serialization verified; exact teacher and all QAT training requirements unchanged')
save(Q/'PREPARED_SAFE_METADATA_V49.json',prepared)
owner=(Q/'fixed10_qat_owner_v44.py').read_text()
owner=owner.replace("read(Q/'PREPARED.json')","read(Q/'PREPARED_SAFE_METADATA_V49.json')").replace("read(Q/'CPU_PREFLIGHT.json')","read(Q/'CPU_PREFLIGHT_SAFE_METADATA_V49.json')")
owner=owner.replace("Q/'source/source-manifest.json'","Path(prepared['source'])/'source-manifest.json'")
owner=owner.replace("Q/'source'/name","Path(prepared['source'])/name")
owner=owner.replace("Q/'source/planning_score.py'","Path(prepared['source'])/'planning_score.py'")
owner=owner.replace("Q/'source/train_task_qat.py'","Path(prepared['source'])/'train_task_qat.py'")
anchor=" frozen=read(Path(prepared['source'])/'source-manifest.json')"
assert owner.count(anchor)==1
owner=owner.replace(anchor," assert sha(Path(prepared['source'])/'source-manifest.json')==proof['QAT_source_manifest_sha256']\n"+anchor)
file=Q/'fixed10_qat_owner_v49.py';compile(owner,str(file),'exec');file.write_text(owner)
worker=subprocess.Popen(['/opt/qawm-contact/envs/train/bin/python','-u',str(file)],
 env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),cwd='/opt/qawm-contact',
 stdout=(Q/'owner-safe-metadata-v49.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(schema='qawm-QAT-safe-metadata-amendment-v49',pid=worker.pid,epoch=time.time(),
 active_prepared=dict(path=str(Q/'PREPARED_SAFE_METADATA_V49.json'),sha256=sha(Q/'PREPARED_SAFE_METADATA_V49.json')),
 source=dict(path=str(source),sha256=sha(source/'source-manifest.json')),proof=dict(path=str(Q/'CPU_PREFLIGHT_SAFE_METADATA_V49.json'),sha256=sha(Q/'CPU_PREFLIGHT_SAFE_METADATA_V49.json')),
 actual_QAT_optimizer_updates=0,metadata_safe_load_roundtrip_passed=True,weights_or_training_unchanged=True)
save(Q/'ACTIVE_QAT_BINDING.json',v)
doc=Path('/opt/qawm-contact/source-v4-kernel5/Mini/doc');save(doc/'QAT_metadata_serialization_fix_v49_20261103.json',v)
with (doc/'past_experiment.md').open('a') as f:f.write('\n\n### 2026-11-03 QAT metadata serialization V49\nBefore any GPU QAT/calibration worker started, CPU reproduction showed torch.__version__ is a TorchVersion subclass rejected by weights_only=True. Preserve original V44source and queue records; clone the source and store the version as str. Safe-load metadata roundtrip passes. Only our live waiting CPU queue was superseded; all NN/physical equations, teacher,10data,300paired commits and profiles unchanged. Active binding is QAT-fixed10-v44/ACTIVE_QAT_BINDING.json. Actual QAT updates remain0.\n')
print(json.dumps(v))
"""
if __name__=='__main__':
 c=connection('10.103.9.37',50791)
 try:
  v=json.loads(execute(c,'env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /opt/qawm-contact/envs/train/bin/python -c '+shlex.quote(REMOTE),timeout=30))
  (HERE/'QAT_SAFE_METADATA_AMENDMENT_V49.json').write_text(json.dumps(v,indent=2),encoding='utf8');print(json.dumps(v))
 finally:c.close()
