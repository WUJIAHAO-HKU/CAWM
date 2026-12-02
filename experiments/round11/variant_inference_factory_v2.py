"""Restore the actual named architecture and its actual trained tensors."""
from pathlib import Path
import hashlib,importlib.util,sys


def restore(payload,*,runtime_path,runtime_sha256,variant_helper_path,variant_helper_sha256,
            expected_variant,device='cpu',backend='tensor',allow_observer_migration=False):
    from full_model import restore_full_model
    protocol=payload['training_protocol'];actual=protocol.get('variant_id','M0')
    if actual!=expected_variant:raise RuntimeError('Checkpoint is not the requested trained variant')
    path=Path(variant_helper_path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=variant_helper_sha256:raise RuntimeError('Variant constructor changed')
    if actual!='M0' and protocol.get('variant_helper_sha256')!=variant_helper_sha256:
        raise RuntimeError('Actual checkpoint used another variant constructor')
    name='verified_qawm_variant_'+variant_helper_sha256[:16]
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,path);helper=importlib.util.module_from_spec(spec)
        sys.modules[name]=helper;spec.loader.exec_module(helper)
    else:helper=sys.modules[name]
    if Path(helper.__file__).resolve()!=path.resolve():raise RuntimeError('Stale variant-constructor import')
    model=restore_full_model(payload,runtime_path=runtime_path,runtime_sha256=runtime_sha256,
        device=device,backend=backend,variant_builder=helper.build_variant if actual!='M0' else None,
        allow_observer_migration=allow_observer_migration).eval()
    count=sum(p.numel() for p in model.parameters())
    if count!=protocol['logical_parameters']:raise RuntimeError('Restored architecture differs from the actual trained inventory')
    if actual=='A2' and type(model.graph).__name__!='PooledRelationMLP':raise RuntimeError('A2 message-passing replacement missing')
    if actual=='A1' and type(model.posterior).__name__!='NoCarryGRU':raise RuntimeError('A1 history ablation missing')
    if actual=='A3' and (hasattr(model,'residual_head') or hasattr(model,'residual_load_adapter')):
        raise RuntimeError('A3 still contains the removed residual modules')
    inventory=dict(variant=actual,model_class=type(model).__name__,graph_class=type(model.graph).__name__,
        posterior_class=type(model.posterior).__name__,neural_parameters=count,
        trained_active_parameters=protocol.get('active_parameters'),
        actual_training_updates=payload['resume']['phase_updates'],
        variant_helper_sha256=variant_helper_sha256,checkpoint_not_relabelled=True,
        ablation_definition=getattr(model,'ablation_definition',None))
    return model,inventory
