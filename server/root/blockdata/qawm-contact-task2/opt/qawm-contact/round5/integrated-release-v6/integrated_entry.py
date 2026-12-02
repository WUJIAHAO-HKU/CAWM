"""Flat, versioned physics installer for a matched30nN development predictor.

The release builder places this file next to every physics dependency and
component-manifest receipt. Native Mini model code is supplied by the caller.
No observer/data/training flag or neural tensor is silently changed here.
"""
import hashlib,importlib,json,sys
from pathlib import Path
import torch

def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _verify_release(root):
    path=root/'source-manifest.json';doc=json.loads(path.read_text())
    for name,digest in doc['files'].items():
        file=(root/name).resolve()
        if not file.is_relative_to(root.resolve()) or _sha(file)!=digest:raise ValueError('Integrated release changed:'+name)
    return doc,_sha(path)

def _local_import(name,root,files):
    module=importlib.import_module(name);actual=Path(module.__file__).resolve()
    expected=files.get(name+'.py')
    if expected is None or _sha(actual)!=expected:raise RuntimeError('Stale/wrong integrated helper:'+str(actual))
    # Byte-identical shared robot/CAD classes are allowed to have been loaded
    # by the chosen RGB sensor; a differing algorithm is always rejected.
    return module

class IntegratedAuditMixin:
    def step(self,state,action,local_impulse=None):
        result=super().step(state,action,local_impulse)
        base=getattr(self,'_valid_during_step',None)
        position=getattr(self,'last_position_audit',None)
        residual=getattr(self,'last_load_aware_residual_audit',None)
        if not torch.is_tensor(base) or position is None or residual is None:
            raise RuntimeError('Integrated prediction requires baseline, position and load-aware audits')
        flags=base.bool()&position['feasible'].bool()&residual['valid'].bool()
        if hasattr(self,'_guard_hit_during_step'):flags=flags&(~self._guard_hit_during_step)
        self.last_physics_feasible=flags.detach().clone()
        self.last_integrated_physics_audit=dict(feasible=self.last_physics_feasible,
            baseline=base.detach().clone(),position=position['feasible'].detach().clone(),
            residual=residual['valid'].detach().clone())
        if self._integrated_strict and not bool(flags.all()):raise RuntimeError('Integrated physical feasibility gate failed')
        return result

def prepare_integrated_model(model,*,backend='tensor',compile_geometry=False,strict=False,observer_source=None):
    """Install explicit physics; callers must retain all horizon validity flags.

    strict=False permits a planner to reject invalid candidates individually.
    It never turns a missing/false audit into a qualified candidate. strict=True
    raises on any invalid row and is suitable for bounded numerical fitting.
    """
    root=Path(__file__).resolve().parent;doc,release_sha=_verify_release(root)
    if backend not in ('tensor','cudagraph'):raise ValueError('Use validated tensor AD or CUDAgraph inference backend')
    sys.path.insert(0,str(root))
    for name in ('robot_geometry','cad_needle_physics','cad_contact_physics','contact_math_kernel',
                 'tiny_qp_tensors','pressure_selection','implicit_drive','fast_predictor',
                 'small_position_qp','continuous_position','load_aware_residual','normal_feasibility','load_aware_step'):
        _local_import(name,root,doc['files'])
    for name in ('coupled_repair','pressure_lower_bound','coupled_normal_completion'):
        if name+'.py' in doc['files']:_local_import(name,root,doc['files'])
    force=_local_import('integrated_force_profile',root,doc['files'])
    force.prepare_force_matched_model(model,full_condition=root/'full-condition.json',backend=backend,compile_geometry=compile_geometry)
    model.physics.strict=bool(strict)
    from load_aware_step import install_load_aware_residual
    from continuous_position import install_continuous_position
    model.physics=install_load_aware_residual(model.physics)
    model.physics=install_continuous_position(model.physics)
    base=type(model.physics)
    model.physics.__class__=type('Integrated'+base.__name__,(IntegratedAuditMixin,base),{})
    model.physics._integrated_strict=bool(strict)
    model.force_profile['checkpoint_requires']='prepare_integrated_model from the bound flat release'
    model.force_profile['integrated_release_sha256']=release_sha
    model.integrated_physics_provenance=dict(release_manifest_sha256=release_sha,
        full_condition_sha256=doc['full_condition_sha256'],components=doc['components'],
        residual_control_period_s=model.physics.load_aware_control_period_s,
        backend=backend,compile_geometry=compile_geometry,strict=strict,
        observer_source=None if observer_source is None else str(Path(observer_source)),
        observer_manifest_sha256=None if observer_source is None else _sha(Path(observer_source)/'source-manifest.json'),
        optimizer_updates_added=0,qualification_promoted=False,
        valid_flag_contract='Clone baseline+position+residual+last_physics_feasible after EACHcontrol and AND across horizon; re-evaluate weighted MPPI mean separately')
    return model
