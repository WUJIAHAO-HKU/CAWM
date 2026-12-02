"""Bounded TRAIN-only preflight of actual neural states through full H1."""
from pathlib import Path
import os,sys,json,time,shutil,traceback
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
import torch
torch.set_num_threads(2)
B=Path('/opt/qawm-contact');r=B/'round11/matched-contact-campaign-v5-visual-reference'
runtime=B/'round11/integrated-release-v7-margin2';out=r/'diagnostics/current-neural-H1-mid';out.mkdir(parents=True,exist_ok=False)
sys.path[:0]=[str(r/'source'),str(runtime),str(B/'source-v4-kernel5'),str(B/'round11/canonical-runtime-v7')]
from full_model import restore_full_model
from joint_data import PublicJointEpisodes
from joint_objective import screen_neural_window,batch_windows,full_joint_objective
from exact_repair_exit import install as install_repair
status=dict(phase='setup',pid=os.getpid(),actual_optimizer_updates=0,training_only=True,GPU_used=False)
def save(**x):
 status.update(x,epoch=time.time());p=out/'status.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(status,indent=2));q.replace(p)
save();started=time.time()
try:
 shutil.copyfile(r/'runs/M0/seed0/grounding/checkpoint.pt',out/'checkpoint.pt')
 payload=torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=True)
 model=restore_full_model(payload,runtime_path=str(runtime),runtime_sha256=payload['training_protocol']['runtime_manifest_sha256']).eval()
 install_repair(model.physics,enable_training=True)
 b=json.loads((r/'READY.json').read_text())['bindings']
 data=PublicJointEpisodes(b['dataset']['path'],b['dataset']['sha256'],b['labels']['path'],b['labels']['sha256'],
  b['quality']['path'],b['quality']['sha256'],events=b['events']['path'],event_sha=b['events']['sha256'],reward_sidecar=b['rewards']['path'],reward_sha=b['rewards']['sha256'])
 selected=[];draws=[];used=set()
 with torch.no_grad():
  for i,start in data.windows('train',3,1):
   if i in used:continue
   e=data.episodes[i];f=start+3
   target=bool((e['fit']['fit_valid'][f+1:f+2].bool()&e['fit']['com_projection_visible'][f+1:f+2].bool().any(-1)).any())
   if not target:continue
   eligible,screen=screen_neural_window(model,e,start,3,'cpu')
   draws.append(dict(episode_id=e['entry']['episode_id'],start=start,eligible=eligible,screen=screen))
   if eligible:selected.append((e,start));used.add(i)
   if len(selected)==4:break
  save(phase='full_H1_forward',parent_phase_updates=payload['resume']['phase_updates'],screen_draws=draws,
    selected=[dict(episode_id=e['entry']['episode_id'],start=s) for e,s in selected])
  if len(selected)!=4:raise RuntimeError('Not enough distinct-episode valid neural windows for B4')
  loss,motion,stats=full_joint_objective(model,batch_windows(selected,3,1),0,3,1,'cpu')
  save(phase='complete' if loss is not None else 'objective_rejected',objective_accepted=loss is not None,
    loss=None if loss is None else float(loss),motion_support=None if motion is None else bool(motion),stats=stats,
    elapsed_s=time.time()-started,
    scope='Current intermediate visual checkpoint TRAIN B4 H1 numerical preflight; no optimizer, no task success, no formal prediction metric')
except BaseException as error:
 save(phase='failed',error=repr(error),traceback=traceback.format_exc(),elapsed_s=time.time()-started);raise
