"""Freeze a small-data matched comparison; preserve old runs, launch both GPUs."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent;D='/opt/qawm-contact/round11/full-task-fixed10-matched-v1'
c=connection('10.103.9.37',50791);s=c.open_sftp()
try:
 for name in ['fixed10_training_owner.py','fixed10-ablation-variants.py']:
  s.put(str(H/name),D+('/ablation_variants.py' if 'ablation-' in name else '/'+name))
 code=r'''from pathlib import Path
import hashlib,json,os,shutil,signal,subprocess,sys,time
import torch
torch.set_num_threads(1)
B=Path('/opt/qawm-contact');D=Path(DEST);OLD=B/'round11/full-task-600Hz-snapshot9-stage1-v1';T=B/'round11/matched-contact-campaign-v5-visual-reference'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
assert not (D/'TRAINING_DEPLOY.json').exists()
(D/'entry').mkdir(exist_ok=True)
trainer=(OLD/'entry/train_full_joint.py').read_text().replace('fine-tuning on9 complete600Hz training trajectories','fine-tuning on10 complete600Hz training trajectories')
compile(trainer,'fixed10-trainer.py','exec');(D/'entry/train_full_joint.py').write_text(trainer)
shutil.copy2(OLD/'entry/training_recipe.py',D/'entry/training_recipe.py')
recipe=json.loads((OLD/'entry/training-recipe-contract.json').read_text())
recipe.update(initialization='Declared matched5000-grounding+100H1+100H5 pretraining; weights-only task fine-tuning. A1/A3 controlled removal from M0 parent; A2 own equally pretrained graph replacement.',current_stage='Fixed10 full-task small-data comparison; same100updates perH1/H5/H10 andB4 for all variants')
save(D/'entry/training-recipe-contract.json',recipe)
sys.path[:0]=[str(T/'source'),str(B/'round11/integrated-release-v7-margin2'),str(B/'source-v4-kernel5')]
from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig
import importlib.util
spec=importlib.util.spec_from_file_location('fixed10_variants',D/'ablation_variants.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
for variant in ['M0','A2','A1','A3']:
 source_variant='A2' if variant=='A2' else 'M0';src=T/'runs'/source_variant/'seed0/H5/checkpoint.pt'
 payload=torch.load(src,map_location='cpu',weights_only=True)
 assert payload['resume']['phase_updates']==dict(grounding=5000,H1=100,H5=100,H10=0)
 assert payload['training_protocol']['variant_id']==source_variant
 target=D/'initializers'/variant;target.mkdir(parents=True,exist_ok=True)
 frozen=target/'checkpoint.pt'
 intervention=None
 if variant in ['M0','A2']:shutil.copy2(src,frozen)
 else:
  torch.manual_seed(0);model=module.build_variant(NativeCubeModelConfig(**payload['config']),variant)
  filtered={k:v for k,v in payload['state_dict'].items() if k in model.state_dict()}
  model.load_state_dict(filtered,strict=True)
  intervention=dict(schema='explicit-pretrained-ablation-initialization-v1',parent_variant='M0',target_variant=variant,
    definition=module.VARIANTS[variant],source_parent_checkpoint=str(src),source_parent_sha256=sha(src),
    removed_tensor_keys=sorted(set(payload['state_dict'])-set(filtered)),new_target_variant_training_updates=0,
    method='Instantiate actual variant and strictly load every retained parent tensor; this file is an initializer, not trained ablation evidence')
  payload['state_dict']=model.state_dict();payload['training_protocol']=dict(payload['training_protocol'],variant_id=variant,
    explicit_ablation_initializer=intervention,variant_helper_sha256=sha(D/'ablation_variants.py'),
    logical_parameters=sum(p.numel() for p in model.parameters()))
  torch.save(payload,frozen)
 save(target/'INITIALIZATION.json',dict(initial_checkpoint=str(frozen),sha256=sha(frozen),source_checkpoint=str(src),source_sha256=sha(src),
   source_variant=source_variant,target_variant=variant,prior_phase_updates=payload['resume']['phase_updates'],
   explicit_ablation_intervention=intervention,new_fixed10_optimizer_updates=0,optimizer_transferred=False))
# Stop only the exact four project actors being superseded; preserve all checkpoints.
owned=[]
for pid,entry in [(535776,OLD/'fulltask_snapshot9_training_owner.py'),(535777,OLD/'entry/train_full_joint.py'),
 (491328,T/'matched_experiment_owner_v13_exact_graph.py'),(534801,T/'phase-H10/entry/train_full_joint.py')]:
 q=Path('/proc')/str(pid)/'cmdline'
 if q.exists() and str(entry).encode() in q.read_bytes().split(bytes([0])):
  owned.append(dict(pid=pid,cmd=q.read_bytes().replace(bytes([0]),b' ').decode()));os.kill(pid,signal.SIGTERM)
save(D/'OLD_RUN_PRIORITY_HANDOFF.json',dict(owned_actors=owned,all_old_checkpoints_and_logs_preserved=True,epoch=time.time()))
deadline=time.time()+30
while time.time()<deadline:
 alive=[x for x in owned if (Path('/proc')/str(x['pid'])/'cmdline').exists() and (Path('/proc')/str(x['pid'])/'cmdline').read_bytes()]
 if not alive:break
 time.sleep(.3)
for x in alive:
 p=Path('/proc')/str(x['pid'])/'cmdline'
 if p.exists() and p.read_bytes().replace(bytes([0]),b' ').decode()==x['cmd']:os.kill(x['pid'],signal.SIGKILL)
contract=dict(schema='qawm-fixed10-matched-small-data-campaign-v1',snapshot_sha256=sha(D/'SNAPSHOT10.json'),
 fixed_training_episode_count=10,no_further_collection_required=True,native_physics_hz=600,control_hz=10,
 variants=module.VARIANTS,effective_batch=4,joint_horizons=[1,5,10],actual_update_targets=[100,100,100],
 initializer_policy=recipe['initialization'],full_M0_neural_architecture_unchanged=True,
 physics_solver_and_all_M0_prediction_heads_retained=True,lr_vision=1e-5,lr_other=1e-4,weight_decay=1e-4,
 evaluation_budget=dict(H=5,K=16,I=1,profile='FP32'),
 first_results='Prespecified H1 interim development2 pervariant; same completed-stage comparison only',
 final_results='Frozen H10 checkpoint evaluated once on32 fresh paired nominal resets,300controls each; no checkpoint selection from final outcomes',
 test_seeds=list(range(2026111701,2026111733)),development_seeds=[2026112101,2026112102],
 small_data_warm_start_comparison_not_from_scratch_claim=True,epoch=time.time())
save(D/'CAMPAIGN_CONTRACT.json',contract)
actors=[]
for gpu in [0,1]:
 p=subprocess.Popen([str(B/'envs/train/bin/python'),'-u',str(D/'fixed10_training_owner.py'),str(gpu)],
  env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
  stdout=(D/('owner-GPU'+str(gpu)+'.log')).open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
 actors.append(dict(gpu=gpu,pid=p.pid,variants=['M0','A3'] if gpu==0 else ['A2','A1']))
value=dict(root=str(D),actors=actors,training_episodes=10,full_main_architecture_unchanged=True,epoch=time.time());save(D/'TRAINING_DEPLOY.json',value);print(json.dumps(value))
'''.replace('Path(DEST)','Path('+repr(D)+')')
 v=json.loads(execute(c,'/opt/qawm-contact/envs/train/bin/python -c '+shlex.quote(code),timeout=50));(H/'FIXED10_MATCHED_TRAINING_DEPLOY.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:s.close();c.close()
