"""Stage a matched corrected-backend curriculum without mutating prior runs."""
from pathlib import Path
import json,shlex,hashlib
from transfer_public_targets import connection,mkdir,read
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
B='/opt/qawm-contact';N=B+'/round11/fixed10-grasp-repaired-v2';V=B+'/round11/canonical-runtime-v23-synchronous-grasp'
native=connection('219.223.181.7',25118);a100=connection('10.103.9.37',50791);s=native.open_sftp();t=a100.open_sftp()
try:
 for variant,source in [('M0','visual-pose-repair-v1'),('A2','visual-pose-repair-A2-v1')]:
  status=read(s,G+'/'+source+'/status.json')
  if status['phase']!='auxiliary_candidate_exported':raise RuntimeError(variant+' matched visual initializer not complete: '+status['phase'])
  destination=N+'/initializers/'+variant;mkdir(t,destination)
  with s.open(G+'/'+source+'/checkpoint.pt','rb') as src,t.open(destination+'/checkpoint.pt.pending','wb') as dst:
   dst.set_pipelined(True);src.prefetch();digest=hashlib.sha256()
   while True:
    block=src.read(1024*1024)
    if not block:break
    digest.update(block);dst.write(block)
  t.posix_rename(destination+'/checkpoint.pt.pending',destination+'/checkpoint.pt')
  record=dict(initial_checkpoint=destination+'/checkpoint.pt',sha256=digest.hexdigest(),variant=variant,
      inherited_same_phase_counts=dict(grounding=0,H1=100,H5=10,H10=10),same_visual_auxiliary_updates=48,
      auxiliary_episode=202611030002,auxiliary_steps_not_world_updates=True,formal_result=False)
  with t.open(destination+'/INITIALIZATION.json','w') as f:f.write(json.dumps(record,indent=2))
 mkdir(t,V)
 for name in ['contact_batch_independence_v7.py','actuator_tracking_v9.py','estimated_contact_geometry_v12.py','sticking_floor_feasibility_v13.py','matched_contact_activation_v19.py','synchronous_contact_integration_v21.py']:
  with s.open(G+'/source-v22-synchronous/'+name,'rb') as f:data=f.read()
  with t.open(V+'/'+name,'wb') as f:f.write(data)
 t.put(str(H/'grasp_dynamics_repair_v22.py'),V+'/grasp_dynamics_repair_v22.py')
 with s.open(str(Path(G).parent).replace('\\','/')+'/fixed10-matched-evaluation-v3-measurement-tolerance/package-contact-root-v6/predictor_substep_candidate.py','rb') as f:data=f.read()
 with t.open(V+'/predictor_substep_candidate.py','wb') as f:f.write(data)
 code=r'''from pathlib import Path
import json,hashlib,shutil,os
B=Path('/opt/qawm-contact');D=B/'round11/full-task-fixed10-matched-v1';N=B/'round11/fixed10-grasp-repaired-v2'
old=B/'round11/canonical-runtime-v18-stable-RGB-contact-likelihood';V=B/'round11/canonical-runtime-v23-synchronous-grasp'
new_helpers={'contact_batch_independence_v7.py','actuator_tracking_v9.py','estimated_contact_geometry_v12.py',
 'sticking_floor_feasibility_v13.py','matched_contact_activation_v19.py','synchronous_contact_integration_v21.py',
 'grasp_dynamics_repair_v22.py','predictor_substep_candidate.py'}
for p in old.iterdir():
 if p.is_file() and p.name not in new_helpers and p.name!='source-manifest.json':shutil.copy2(p,V/p.name)
runner=V/'run_canonical_backend.py';text=runner.read_text()
anchor='    result=original_prepare(model,*a,**kw)'
assert text.count(anchor)==1
text=text.replace(anchor,anchor+"\n    from grasp_dynamics_repair_v22 import install_math\n    math_repair=install_math(model,Path(args[args.index('--runtime')+1])/'full-condition.json')")
anchor="    if entry.name=='train_full_joint.py':early_handles.append(install_early(model,output))"
assert text.count(anchor)==1
text=text.replace(anchor,"    from grasp_dynamics_repair_v22 import install_kinematics\n    kinematic_repair=install_kinematics(model)\n    from predictor_substep_candidate import install as numerical_resolution\n    resolution_receipt=numerical_resolution(model.physics,.002)\n    model.integrated_physics_provenance['grasp_dynamics_repair']=dict(math=math_repair,kinematics=kinematic_repair,resolution=resolution_receipt)\n    (output/'GRASP_DYNAMICS_REPAIR.json').write_text(json.dumps(model.integrated_physics_provenance['grasp_dynamics_repair'],indent=2))\n"+anchor)
compile(text,'repaired-canonical-v23.py','exec');runner.write_text(text)
# The resolution helper is already bound by the prior native/inference code;
# use the same ordinary0.5/1/2ms candidate selector implementation here.
candidate=B/'round11/matched-contact-campaign-v5-visual-reference'
paths=list(B.glob('round11/**/predictor_substep_candidate.py'))
if not (V/'predictor_substep_candidate.py').exists():
 assert paths;shutil.copy2(paths[0],V/'predictor_substep_candidate.py')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
manifest=dict(schema='qawm-corrected-complete-contact-backend-v23',files={p.name:sha(p) for p in V.glob('*.py')},
 physics_amendment='Synchronized object/jaw integration, per-row contact and geometric uncertainty handling, matched2umcontact detection',
 complete_neural_architecture_retained=True)
(V/'source-manifest.json').write_text(json.dumps(manifest,indent=2))
for name in ['DATA_READY.json','SNAPSHOT10.json','ablation_variants.py']:shutil.copy2(D/name,N/name)
if not (N/'entry').exists():(N/'entry').symlink_to(D/'entry',target_is_directory=True)
owner=(D/'fixed10_interleaved_training_owner.py').read_text()
owner=owner.replace("BACKEND=B/'round11/canonical-runtime-v18-stable-RGB-contact-likelihood'","BACKEND=B/'round11/canonical-runtime-v23-synchronous-grasp'")
owner=owner.replace("gpu=int(sys.argv[1]);variants=['M0','A3'] if gpu==0 else ['A2','A1']","gpu=int(sys.argv[1]);variants=['M0'] if gpu==0 else ['A2']")
owner=owner.replace('schedule=[(1,100),(5,10),(10,10),(5,100),(10,100)]','schedule=[(1,10),(5,10),(10,10),(1,100),(5,100),(10,100)]')
assert 'canonical-runtime-v23-synchronous-grasp' in owner and 'schedule=[(1,10)' in owner
compile(owner,'repaired-owner-v23.py','exec');(N/'fixed10_interleaved_training_owner.py').write_text(owner)
protocol=dict(schema='qawm-fixed10-corrected-physics-training-v2',data=json.loads((N/'DATA_READY.json').read_text()),
 source_backend=dict(path=str(V),sha256=sha(V/'source-manifest.json')),
 common_visual_auxiliary_updates=48,common_auxiliary_source_episode=202611030002,
 inherited_world_phase_counts=dict(grounding=0,H1=100,H5=10,H10=10),
 new_corrected_backend_phase_counts_start_at_zero=True,final_new_joint_updates=dict(H1=100,H5=100,H10=100),
 early_development_curriculum=[[1,10],[5,10],[10,10],[1,100],[5,100],[10,100]],
 complete_effective_batch=4,all_active_NN_modules_trainable=True,matched_variants=['M0','A2'],
 remaining_ablations=['A1','A3'],remaining_ablations_state='Queued for matched corrected-backend initializers; prior runs preserved',
 protected_test_consumed=False,formal_result=False)
(N/'REPAIRED_TRAINING_PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
print(json.dumps(dict(root=str(N),backend=protocol['source_backend'],variants=protocol['matched_variants'],complete_architecture=True,new_data=0)))
'''
 v=json.loads(execute(a100,'python3 -c '+shlex.quote(code),timeout=30))
 (H/'REPAIRED_PARALLEL_TRAINING_READY_V23.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:s.close();t.close();native.close();a100.close()
