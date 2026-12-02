"""Restore actual named variants with the frozen observer/runtime contract."""
from pathlib import Path
import hashlib,importlib.util,sys

def restore(payload,*,runtime_path,runtime_sha256,variant_helper_path,variant_helper_sha256,
            expected_variant,device='cpu',backend='tensor'):
    from full_model import restore_full_model
    actual=payload['training_protocol'].get('variant_id','M0')
    if actual!=expected_variant:raise RuntimeError('Checkpoint is not the requested variant')
    helper_path=Path(variant_helper_path)
    if hashlib.sha256(helper_path.read_bytes()).hexdigest()!=variant_helper_sha256:
        raise RuntimeError('Frozen variant constructor changed')
    if actual!='M0' and payload['training_protocol'].get('variant_helper_sha256')!=variant_helper_sha256:
        raise RuntimeError('Variant checkpoint used a different constructor')
    name='verified_qawm_variant_constructor'
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,helper_path)
        helper=importlib.util.module_from_spec(spec);sys.modules[name]=helper;spec.loader.exec_module(helper)
    else:helper=sys.modules[name]
    if Path(helper.__file__).resolve()!=helper_path.resolve():raise RuntimeError('Stale variant constructor import')
    model=restore_full_model(payload,runtime_path=runtime_path,runtime_sha256=runtime_sha256,
        device=device,backend=backend,variant_builder=helper.build_variant if actual!='M0' else None)
    model.eval()
    inventory=dict(variant=actual,neural_parameters=sum(p.numel() for p in model.parameters()),
        graph_class=type(model.graph).__name__,model_class=type(model).__name__,
        physical_runtime=model.integrated_physics_provenance,
        actual_training_updates=payload.get('resume',{}).get('phase_updates'),
        variant_helper_sha256=variant_helper_sha256,checkpoint_not_relabelled=True)
    return model,inventory
