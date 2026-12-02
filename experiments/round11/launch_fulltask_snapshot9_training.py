"""Version the existing full trainer with explicit weights-only dataset transfer."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
D='/opt/qawm-contact/round11/full-task-600Hz-snapshot9-stage1-v1'
c=connection('10.103.9.37',50791);s=c.open_sftp()
try:
 mkdir(s,D+'/entry')
 text=(HERE/'fulltask-training-trainer-current.py').read_text(encoding='utf-8')
 text=text.replace('    a=p.parse_args();', "    p.add_argument('--initialize-from');p.add_argument('--initialize-from-sha')\n    a=p.parse_args();",1)
 assert text.count("p.add_argument('--initialize-from')")==1
 text=text.replace("    out.mkdir(parents=True,exist_ok=bool(a.resume))", "    if a.initialize_from and (a.resume or not a.development_only or (out/'checkpoint.pt').exists()):raise ValueError('Weights-only initial transfer requires a new explicitly nonfinal stage; existing runs use resume')\n    out.mkdir(parents=True,exist_ok=bool(a.resume) or bool(a.initialize_from))",1)
 text=text.replace('torch.set_num_threads(3);','torch.set_num_threads(1);',1)
 text=text.replace("sys.path[:0]=[str(Path(a.model_source).resolve()),str(Path(a.runtime).resolve())]", "sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(a.model_source).resolve()),str(Path(a.runtime).resolve())]",1)
 text=text.replace('        payload=None\n', '        payload=None;initialization_record=None\n',1)
 text=text.replace("            model.load_state_dict(payload['state_dict'],strict=True)\n        else:model=make_model(NativeCubeModelConfig(keypoint_kernel_size=5))", """            model.load_state_dict(payload['state_dict'],strict=True)
            initialization_record=payload['training_protocol'].get('initial_weights_only_transfer')
        elif a.initialize_from:
            if not a.initialize_from_sha or sha(a.initialize_from)!=a.initialize_from_sha:raise ValueError('Initial full-model checkpoint SHA mismatch')
            warm=torch.load(a.initialize_from,map_location='cpu',weights_only=True)
            if warm['architecture']!=ARCHITECTURE or warm['training_protocol']['variant_id']!=a.variant:raise ValueError('Full architecture/variant differs from initializer')
            model=make_model(NativeCubeModelConfig(**warm['config']));model.load_state_dict(warm['state_dict'],strict=True)
            initialization_record=dict(path=a.initialize_from,sha256=a.initialize_from_sha,prior_actual_phase_updates=warm['resume']['phase_updates'],
                same_architecture_strict_load=True,optimizer_transferred=False,new_phase_update_counts_start_at_zero=True)
            del warm
        else:model=make_model(NativeCubeModelConfig(keypoint_kernel_size=5))""",1)
 anchor='        if payload:\n            previous=payload[\'training_protocol\']'
 replacement="""        if initialization_record:
            protocol.update(initialization='Explicit strict full-model weights-only transfer from short-trajectory pretraining; joint training on frozen complete-task snapshot',
                initial_weights_only_transfer=initialization_record,
                current_stage='Full architecture stage1 joint fine-tuning on9 complete600Hz training trajectories',
                final_paper_generalization_or_SR_claim=False)
        if payload:
            previous=payload['training_protocol']"""
 assert text.count(anchor)==1;text=text.replace(anchor,replacement,1)
 compile(text,'snapshot9-full-trainer.py','exec')
 with s.open(D+'/entry/train_full_joint.py','w') as f:f.write(text)
 s.put(str(HERE/'training_recipe.py'),D+'/entry/training_recipe.py')
 recipe=json.loads((HERE/'fulltask-training-recipe-existing.json').read_text(encoding='utf-8'))
 recipe['initialization']='Strict full-model weights-only initialization from archived native M0; new optimizer, fixed9 full-task TRAIN episodes, no modules frozen'
 recipe['current_stage']='Full-task stage1 warm-start joint training; not independent final paper evaluation'
 with s.open(D+'/entry/training-recipe-contract.json','w') as f:f.write(json.dumps(recipe,indent=2))
 s.put(str(HERE/'fulltask_snapshot9_training_owner.py'),D+'/fulltask_snapshot9_training_owner.py')
 code=r'''from pathlib import Path
import json,hashlib,subprocess,os,time
D=Path(DEST);assert not (D/'TRAINING_DEPLOY.json').exists()
source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (D/'entry').glob('*') if p.is_file()}
contract=dict(schema='qawm-complete9-full-model-stage1-v1',snapshot_sha256=hashlib.sha256((D/'SNAPSHOT9.json').read_bytes()).hexdigest(),
 entry_source_files=source,initialization=json.loads((D/'INITIALIZATION.json').read_text()),
 architecture='FullVisualQAWMContact,1,098,888parameters,dual RGB+GRU+4node graph+6DoF physics+constrained load-aware residual+all task heads',
 frozen_parameters=False,optimizer='AdamW',effective_batch=4,joint_horizons=[1,5,10],actual_update_targets=[100,100,100],
 lr_vision=1e-5,lr_other=1e-4,weight_decay=1e-4,full_joint_objective_retained=True,
 supervision='Current/past RGB weak image-space targets and causal co-motion bags; original scalar environment rewards only',
 final_independent_SR_or_formal_from_scratch_result=False,epoch=time.time())
(D/'STAGE1_TRAINING_CONTRACT.json').write_text(json.dumps(contract,indent=2))
p=subprocess.Popen(['/opt/qawm-contact/envs/train/bin/python','-u',str(D/'fulltask_snapshot9_training_owner.py')],
 stdout=(D/'training-owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,root=str(D),GPU=0,phase='full_architecture_joint_training_owner_started',effective_batch=4,
 training_snapshot_episodes=9,world_model_architecture_unchanged=True,epoch=time.time());(D/'TRAINING_DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''.replace('Path(DEST)','Path('+repr(D)+')')
 value=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=25));(HERE/'FULLTASK_SNAPSHOT9_TRAINING_DEPLOY.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps(value))
finally:s.close();c.close()
