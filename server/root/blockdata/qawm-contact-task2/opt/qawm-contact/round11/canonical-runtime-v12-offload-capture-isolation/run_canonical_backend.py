"""Run the unchanged scientific trainer with an immutable numerical backend."""
import hashlib,json
from pathlib import Path
import runpy,sys

release=Path(__file__).resolve().parent;B=release.parent.parent;R=B/'round11/matched-contact-campaign-v3'
entry=Path(sys.argv[1]);args=sys.argv[2:]
sys.path[:0]=[str(release),str(entry.parent),args[args.index('--model-source')+1],args[args.index('--runtime')+1],str(B/'source-v4-kernel5')]
import torch,integrated_entry
from cuda_capture_saved_tensor_isolation import install as isolate_capture
isolate_capture()
from canonical_backend import CanonicalBackend
from exact_repair_exit import install as install_repair
from exact_geometry_execution import install as install_geometry_constants
from exact_geometry_autograd import install as install_geometry_AD
geometry_handles=[];contact_handles=[]
from coupled_friction_completion_candidate import install as install_contact_recovery
from normal_projection_history_candidate import install as install_history
output=Path(args[args.index('--output')+1]);original_prepare=integrated_entry.prepare_integrated_model
# In-process stack sampling avoids ptrace, which these servers disallow.
import faulthandler,signal
output.mkdir(parents=True,exist_ok=True)
stack_log=(output/'IN_PROCESS_STACKS.log').open('a')
faulthandler.enable(file=stack_log,all_threads=True)
faulthandler.register(signal.SIGUSR1,file=stack_log,all_threads=True)

original_save=torch.save;handles=[]
from static_target_prune import install as install_static_prune
prune=install_static_prune(output,int(args[args.index('--horizon')+1])) if '--horizon' in args and entry.name=='train_full_joint.py' else None
from rejected_window_cache import install as install_failed_curation
failed_curation=install_failed_curation(output,int(args[args.index('--horizon')+1])) if '--horizon' in args and entry.name=='train_full_joint.py' else None
manifest_sha=hashlib.sha256((release/'source-manifest.json').read_bytes()).hexdigest()
for name,digest in json.loads((release/'source-manifest.json').read_text())['files'].items():
    if hashlib.sha256((release/name).read_bytes()).hexdigest()!=digest:
        raise RuntimeError('Immutable numerical backend changed:'+name)

def prepare(model,*a,**kw):
    result=original_prepare(model,*a,**kw)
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
    contact_handles.append(dict(recovery=install_contact_recovery(model),history=install_history(model)))

    if before!=[(n,id(p),tuple(p.shape)) for n,p in model.named_parameters()]:raise RuntimeError('Numerical backend changed NN parameters')
    handles.append((handle,repair));return result

def save(payload,*a,**kw):
    if isinstance(payload,dict) and 'state_dict' in payload and 'training_protocol' in payload:
        payload=dict(payload,contact_recovery_provenance=dict(executors=contact_handles,source_files={name:json.loads((release/'source-manifest.json').read_text())['files'][name] for name in ['coupled_friction_completion_candidate.py','normal_projection_history_candidate.py']},numerical_admissibility_or_solution_may_change=True,neural_equations_changed=False,mechanical_limits_changed=False),geometry_execution_provenance=dict(verified_geometry=geometry_handles,NN_equations_changed=False),failed_window_curation_provenance=dict(counters=failed_curation,never_accept_unchecked=True,cache_lifetime="until next optimizer step"),static_target_prune_provenance=dict(counts=prune,admission_changed=False,target_values_passed_to_model=False),training_backend_provenance=dict(backend='Canonical tensor CUDA graphs with recurrent input replay',
            immutable_backend_manifest_sha256=manifest_sha,neural_architecture_changed=False,
            snapshots=[dict(kernel=h.snapshot(),repair=r) for h,r in handles]))
    return original_save(payload,*a,**kw)

integrated_entry.prepare_integrated_model=prepare;torch.save=save
sys.argv=[str(entry),*args];runpy.run_path(str(entry),run_name='__main__')
