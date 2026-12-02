from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 s.put(str(H/'queued_final_model_eval_priority_v36.py'),S+'/queued_final_model_eval_priority_v36.py')
 code=r'''from pathlib import Path
import subprocess,os,json,time,hashlib
S=Path(SPATH);existing=S/'FINAL_MODEL_EVAL_PRIORITY_V36_START.json'
if existing.exists():
 old=json.loads(existing.read_text());p=Path('/proc')/str(old['pid'])/'cmdline'
 if p.exists() and b'queued_final_model_eval_priority_v36.py' in p.read_bytes():print(json.dumps(old));raise SystemExit(0)
worker=subprocess.Popen(['python3','-u',str(S/'queued_final_model_eval_priority_v36.py')],
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),
 stdout=(S/'final-model-eval-priority-v36.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
value=dict(pid=worker.pid,phase='unstarted_intermediate_jobs_deferred_for_full_model_evaluation',
 source_sha256=hashlib.sha256((S/'queued_final_model_eval_priority_v36.py').read_bytes()).hexdigest(),
 current_native_episode_interrupted=False,training_or_checkpoint_weights_changed=False,
 final100_100_100_model_selection_rule_unchanged=True,formal_SR=None,epoch=time.time())
existing.write_text(json.dumps(value,indent=2))
doc=Path('/opt/data/private/qawm_assembly/Mini/doc')
(doc/'final_model_evaluation_priority_v36_20261102.json').write_text(json.dumps(value,indent=2))
with (doc/'past_experiment.md').open('a') as f:f.write('\n\n### 2026-11-02: Prioritize final trained models after development feasibility\n\nThe active development episode continues unchanged. Newly queued, unassigned synchronous-backend intermediate checkpoints are deferred so that the prespecified complete100/100/100models can use the native GPUafter the current episode. Assigned episodes, frozen plans, checkpoints, endpoints, raw results and all final-test jobs remain unchanged. This is scheduling based on training stage, not selection based on task outcomes. Actual completed-model SRis still pending.\n')
print(json.dumps(value))'''.replace('SPATH',repr(S))
 v=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=20))
 (H/'FINAL_MODEL_EVAL_PRIORITY_V36_START.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:s.close();c.close()
