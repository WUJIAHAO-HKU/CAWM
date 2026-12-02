"""Freeze predeclared validation/test groups without authorizing training."""
from pathlib import Path
import os,sys,json,time,hashlib,shutil,importlib.util,traceback
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
import torch,numpy as np
torch.set_num_threads(2)
from rgb_marker_reference import reference
B=Path('/opt/qawm-contact');base=B/'round11';incoming=base/'independent-data-margin2-v1'
out=base/'independent-prediction-frozen-v1';campaign=base/'matched-contact-campaign-v5-visual-reference'
seeds=[*range(2026111501,2026111505),*range(2026111601,2026111609)]
status_file=base/'INDEPENDENT_FREEZE_STATUS.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
 p=Path(p);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)
def status(**v):save(status_file,dict(v,pid=os.getpid(),epoch=time.time(),training_authorized=False))
def link(src,dst):
 if sha(src) is None:raise ValueError('Missing source')
 try:os.link(src,dst)
 except OSError:shutil.copy2(src,dst)
try:
 if (out/'READY.json').exists():raise RuntimeError('Frozen evaluation already exists; do not overwrite')
 deadline=time.time()+18*3600
 while True:
  pending=[s for s in seeds if not (incoming/str(s)/'TERMINAL.json').exists()]
  if not pending:break
  if time.time()>deadline:raise RuntimeError('Independent collection/transfer incomplete; preserve assigned failures')
  status(phase='waiting_reserved_public_data',pending=pending);time.sleep(30)
 out.mkdir(exist_ok=False)
 for name in ['dataset','labels']:(out/name).mkdir()
 de=[];le=[];qe=[];lineage=[];first_dm=None;first_lm=None
 for seed in seeds:
  root=incoming/str(seed);terminal=read(root/'TERMINAL.json')
  if terminal.get('training_authorized') is not False:raise ValueError('Wrong evaluation authorization')
  dm=read(root/'dataset/manifest.json');lm=read(root/'targets/manifest.json')
  if dm.get('training_authorized') is not False:raise ValueError('Evaluation became training data')
  e=dm['episodes'][0];entry=lm['episodes'][0]
  split='validation' if seed<2026111600 else 'prediction_test'
  if int(e['episode_id'])!=seed or e['split']!=split or entry['split']!=split:raise ValueError('Reserved group/role mismatch')
  if seed in [int(e['episode_id']) for e in read(campaign/'data/dataset/manifest.json')['episodes']]:raise ValueError('Train/test leakage')
  if first_dm is None:first_dm=dm;first_lm=lm
  for key in ['camera_condition_sha256','full_native_condition_sha256']:
   if dm[key]!=first_dm[key] or dm[key]!=read(campaign/'data/dataset/manifest.json')[key]:raise ValueError('Condition mismatch')
  rawpath=root/'dataset'/e['shard']
  if sha(rawpath)!=e['sha256']:raise ValueError('Public recording changed')
  raw=torch.load(rawpath,map_location='cpu',weights_only=True);o=raw['observations'];length=len(o['rgb'])
  link(rawpath,out/'dataset'/e['shard'])
  if sha(root/'targets'/entry['shard'])!=entry['sha256']:raise ValueError('RGB/CAD labels changed')
  fit=torch.load(root/'targets'/entry['shard'],map_location='cpu',weights_only=True)
  refs=[];masks=[];reports=[]
  for frame in range(length):
   pixel,mask,report=reference(o['rgb'][frame].permute(0,2,3,1).numpy(),o['intrinsic'][frame].numpy(),
    o['camera_to_world'][frame].numpy(),float(o['support_plane_z_m'][frame].reshape(-1)[0]))
   refs.append(pixel);masks.append(mask);reports.append(report)
  fit['marker_projection_px']=torch.tensor(np.array(refs),dtype=torch.float32)
  fit['marker_reference_valid']=torch.tensor(np.array(masks),dtype=torch.bool)
  torch.save(fit,out/'labels'/entry['shard']);entry=dict(entry,sha256=sha(out/'labels'/entry['shard']))
  for key,digest_key in [('measurement_cache','measurement_cache_sha256'),('report','report_sha256')]:
   if sha(root/'targets'/entry[key])!=entry[digest_key]:raise ValueError('Target provenance changed')
   link(root/'targets'/entry[key],out/'labels'/entry[key])
  report_name='episode-'+str(seed)+'-marker-reference.json';save(out/'labels'/report_name,reports)
  entry.update(marker_reference_report=report_name,marker_reference_report_sha256=sha(out/'labels'/report_name))
  de.append(e);le.append(entry)
  qe.append(dict(episode_id=str(seed),source_shard_sha256=e['sha256'],transition_allowed=[True]*(length-1)))
  lineage.append(dict(seed=seed,role=split,source_dataset_sha256=sha(root/'dataset/manifest.json'),
   source_label_sha256=sha(root/'targets/manifest.json'),actual_public_frames=length,
   original_attempt_action_count=e.get('original_attempt_action_count'),
   original_disallowed_transition=e.get('original_disallowed_transition'),assigned_denominator_retained=True))
 merged=dict(first_dm,episodes=de,training_authorized=False,allowed_training_stage='none_reserved_evaluation',
  role='reserved_validation_and_prediction_test',all_assigned_groups=seeds,
  final_nominal_closed_loop_SR=False,marker_reference_fitter_sha256=sha(base/'rgb_marker_reference.py'))
 save(out/'dataset/manifest.json',merged);dataset_sha=sha(out/'dataset/manifest.json')
 save(out/'dataset/transition-quality-mask.json',dict(schema='qawm-transition-quality-mask-v1',input_to_model=False,
  source_dataset_manifest_sha256=dataset_sha,episodes=qe,purpose='Already QA-screened public prefixes; original assigned failures/censoring retained in group ledger'))
 save(out/'labels/manifest.json',dict(first_lm,episodes=le,source_dataset_manifest_sha256=dataset_sha,
  marker_reference_semantics='Current RGB square-outline geometric centre; same frozen algorithm as TRAIN',
  marker_reference_fitter_sha256=sha(base/'rgb_marker_reference.py'),marker_exact_goal_used=False))
 sys.path[:0]=[str(campaign/'source'),str(base/'integrated-release-v7-margin2'),str(B/'source-v4-kernel5')]
 code=B/'round9/contact-rich-local-fit-v2/generate_weak_events.py'
 spec=importlib.util.spec_from_file_location('frozen_visible_events',code);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 module.generate(out/'dataset/manifest.json',out/'labels/manifest.json',out/'dataset/transition-quality-mask.json',out/'events',
  base/'integrated-release-v7-margin2/declared-robot-colliders.json')
 em=read(out/'events/manifest.json')
 for entry in em['episodes']:
  p=out/'events'/entry['shard'];values=torch.load(p,map_location='cpu',weights_only=True)
  values['attachment_target']=torch.zeros_like(values['event_target']);values['attachment_mask']=torch.zeros_like(values['event_target'])
  # Causal co-motion is not a resolved contact-event test label.
  torch.save(values,p);entry['sha256']=sha(p)
 save(out/'events/manifest.json',em)
 bindings={key:dict(path=str(path),sha256=sha(path)) for key,path in [
  ('dataset',out/'dataset/manifest.json'),('labels',out/'labels/manifest.json'),
  ('quality',out/'dataset/transition-quality-mask.json'),('events',out/'events/manifest.json')]}
 from joint_data import PublicJointEpisodes
 b=bindings;data=PublicJointEpisodes(b['dataset']['path'],b['dataset']['sha256'],b['labels']['path'],b['labels']['sha256'],
  b['quality']['path'],b['quality']['sha256'],events=b['events']['path'],event_sha=b['events']['sha256'])
 save(out/'ASSIGNED_GROUP_LEDGER.json',lineage)
 save(out/'READY.json',dict(phase='frozen_reserved_prediction_data',training_authorized=False,bindings=bindings,
  assigned_groups=seeds,training_group_overlap=False,all_group_accounting_retained=True,
  frozen_before_model_predictions=True,model_predictions_inspected=False,final_closed_loop_SR=False))
 status(phase='complete',root=str(out),assigned_groups=len(seeds),model_predictions_computed=False)
except BaseException as error:
 status(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
