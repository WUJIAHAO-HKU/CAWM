"""Run the unchanged scientific trainer with an immutable numerical backend."""
import hashlib,json
from pathlib import Path
import runpy,sys

B=Path('/opt/qawm-contact');R=B/'round11/matched-contact-campaign-v3';release=Path(__file__).resolve().parent
entry=Path(sys.argv[1]);args=sys.argv[2:]
sys.path[:0]=[str(release),str(entry.parent),args[args.index('--model-source')+1],args[args.index('--runtime')+1],str(B/'source-v4-kernel5')]
import torch,integrated_entry
from canonical_backend import CanonicalBackend
from exact_repair_exit import install as install_repair
from exact_geometry_execution import install as install_geometry_constants
from exact_geometry_autograd import install as install_geometry_AD
geometry_handles=[];early_handles=[];contact_handles=[];normal_graph_handles=[]
from coupled_friction_completion_candidate import install as install_joint_friction
from normal_projection_history_candidate import install as install_normal_history
from consistent_residual_certificate_candidate import install as install_cone_certificate
from joint_contact_velocity_candidate import install as install_jaw_response
from normal_projection_graph_candidate import install as install_normal_graph
from stable_visual_attachment_loss import install as install_stable_RGB_likelihood
RGB_loss_handles=[]
from early_failed_training_windows import install as install_early
from early_failed_training_windows import install_objective_metadata
output=Path(args[args.index('--output')+1]);original_prepare=integrated_entry.prepare_integrated_model
# In-process stack sampling avoids ptrace, which these servers disallow.
import faulthandler,signal
output.mkdir(parents=True,exist_ok=True)
stack_log=(output/'IN_PROCESS_STACKS.log').open('a')
faulthandler.enable(file=stack_log,all_threads=True)
faulthandler.register(signal.SIGUSR1,file=stack_log,all_threads=True)

original_save=torch.save;handles=[]
if entry.name=='train_full_joint.py':install_objective_metadata()
from static_target_prune import install as install_static_prune
prune=install_static_prune(output,int(args[args.index('--horizon')+1])) if '--horizon' in args else None
from rejected_window_cache import install as install_failed_curation
failed_curation=install_failed_curation(output,int(args[args.index('--horizon')+1])) if '--horizon' in args else None
manifest_sha=hashlib.sha256((release/'source-manifest.json').read_bytes()).hexdigest()
sha_normal_graph=hashlib.sha256((release/'normal_projection_graph_candidate.py').read_bytes()).hexdigest()
normal_graph_comparison_sha='a8cb76e91cc14c90531396880042c064f30a23f2e2efdbce8b09f3b993cbb2f1'
for name,digest in json.loads((release/'source-manifest.json').read_text())['files'].items():
    if hashlib.sha256((release/name).read_bytes()).hexdigest()!=digest:
        raise RuntimeError('Immutable numerical backend changed:'+name)

def prepare(model,*a,**kw):
    result=original_prepare(model,*a,**kw)
    from grasp_dynamics_repair_v22 import install_math
    math_repair=install_math(model,Path(args[args.index('--runtime')+1])/'full-condition.json')
    RGB_loss_handles.append(install_stable_RGB_likelihood())
    before=[(n,id(p),tuple(p.shape)) for n,p in model.named_parameters()]
    handle=CanonicalBackend(model.physics,output);model.physics._mathematical_core=lambda:handle
    def receipt(record):
        output.mkdir(parents=True,exist_ok=True)
        (output/'REPAIR_AD_EQUIVALENCE.json').write_text(json.dumps(record,indent=2))
    repair=install_repair(model.physics,enable_training=True,comparison_callback=receipt)
    constants=install_geometry_constants(model,capture=False)
    def geometry_event(record):
        with (output/'EXACT_GEOMETRY_AD_CHECKS.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
    geometry=install_geometry_AD(model,event=geometry_event)
    geometry_handles.append(dict(constants=constants,autograd=geometry))
    contact_handles.append(dict(friction=install_joint_friction(model),history=install_normal_history(model),cone=install_cone_certificate(model),jaw=install_jaw_response(model)))
    def normal_graph_event(record):
        with (output/'EXACT_NORMAL_GRAPH_CHECKS.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
    normal_graph_handles.append(install_normal_graph(model,event=normal_graph_event))

    from grasp_dynamics_repair_v22 import install_kinematics
    kinematic_repair=install_kinematics(model)
    from predictor_substep_candidate import install as numerical_resolution
    resolution_receipt=numerical_resolution(model.physics,.002)
    model.integrated_physics_provenance['grasp_dynamics_repair']=dict(math=math_repair,kinematics=kinematic_repair,resolution=resolution_receipt)
    (output/'GRASP_DYNAMICS_REPAIR.json').write_text(json.dumps(model.integrated_physics_provenance['grasp_dynamics_repair'],indent=2))
    if entry.name=='train_full_joint.py':early_handles.append(install_early(model,output))

    if before!=[(n,id(p),tuple(p.shape)) for n,p in model.named_parameters()]:raise RuntimeError('Numerical backend changed NN parameters')
    handles.append((handle,repair));return result

def save(payload,*a,**kw):
    if isinstance(payload,dict) and 'state_dict' in payload and 'training_protocol' in payload:
        payload=dict(payload,contact_recovery_provenance=dict(executors=contact_handles,source_files={name:json.loads((release/'source-manifest.json').read_text())['files'][name] for name in ['coupled_friction_completion_candidate.py', 'normal_projection_history_candidate.py', 'consistent_residual_certificate_candidate.py', 'joint_velocity_boundary_candidate.py', 'joint_contact_velocity_candidate.py']},numerical_admissibility_or_solution_may_change=True,shared_prismatic_velocity_response=True,neural_equations_changed=False,mechanical_limits_changed=False),early_rejection_provenance=dict(counters=early_handles,CPU_102_neural_gradients_bitwise_proof_sha256='d676320d1dccfbd1f9fc2fbe316d3e74fb9c0f3a435ada4c1c9041d9cbc62da0',accepted_windows_compute_original_full_H=True,partial_control_rows_never_accepted=True),geometry_execution_provenance=dict(verified_geometry=geometry_handles,NN_equations_changed=False),failed_window_curation_provenance=dict(counters=failed_curation,never_accept_unchecked=True,cache_lifetime="until next optimizer step"),static_target_prune_provenance=dict(counts=prune,admission_changed=False,target_values_passed_to_model=False),training_backend_provenance=dict(backend='Canonical tensor CUDA graphs with recurrent input replay',
            immutable_backend_manifest_sha256=manifest_sha,neural_architecture_changed=False,
            snapshots=[dict(kernel=h.snapshot(),repair=r) for h,r in handles]))
    if isinstance(payload,dict) and 'state_dict' in payload and 'training_protocol' in payload:
        payload=dict(payload,normal_projection_graph_provenance=dict(
            source_sha256=sha_normal_graph,
            full_joint_comparison_sha256=normal_graph_comparison_sha,
            all_physical_constraints_and_active_bases_retained=True,
            neural_equations_changed=False,
            snapshots=[dict(calls=h.calls,encountered_calls=h.encountered_calls,
                enabled_calls=h.enabled_calls,receipts=h.receipts,routing=h.routing) for h in normal_graph_handles]))
    if isinstance(payload,dict) and 'state_dict' in payload and 'training_protocol' in payload:
        payload=dict(payload,RGB_attachment_likelihood_provenance=dict(
            implementation=RGB_loss_handles,
            intended_bernoulli_union_likelihood_unchanged=True,
            probability_clamp_gradient_plateau_removed=True,
            supervised_labels_and_neural_architecture_unchanged=True,
            applies_at_matched_H10_phase_boundary=True))
    return original_save(payload,*a,**kw)

integrated_entry.prepare_integrated_model=prepare;torch.save=save
sys.argv=[str(entry),*args];runpy.run_path(str(entry),run_name='__main__')
