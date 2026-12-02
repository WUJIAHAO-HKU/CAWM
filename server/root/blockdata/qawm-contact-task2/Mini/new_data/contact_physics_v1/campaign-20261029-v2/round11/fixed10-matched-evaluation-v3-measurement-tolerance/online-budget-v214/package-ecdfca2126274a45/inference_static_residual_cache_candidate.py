"""Reuse the action/context residual term within each unchanged control step.

The load-conditioned residual is still recomputed on every actual microstep.
Caching is disabled for training/autograd and for a supplied reference solver.
No neural layer, contact constraint or physical integration step is removed.
"""
from pathlib import Path
import hashlib,inspect,textwrap,types,weakref
import torch

def install(model,*,reference_physics=None):
    if getattr(model,'_static_residual_context_cache_installed',False):raise RuntimeError('Use a fresh model')
    if not hasattr(model,'residual_head'):return dict(enabled=False,reason='Named residual-off ablation')
    allowed=(torch.nn.Sequential,torch.nn.Linear,torch.nn.SiLU)
    if any(type(module) not in allowed for module in model.residual_head.modules()):
        return dict(enabled=False,reason='Precision-specific or stateful residual-head modules need separate qualification')
    original=model.predict_control_residual.__func__
    text=textwrap.dedent(inspect.getsource(original))
    anchor='raw=self.residual_head(torch.cat((context,action),-1).float())+self.residual_load_adapter(load)'
    if text.count(anchor)!=1:raise RuntimeError('The complete baseline/load-aware residual method changed')
    reference=weakref.ref(reference_physics) if reference_physics is not None else lambda:None
    cache={};stats=dict(callbacks=0,raw_head_evaluations=0,cache_hits=0,training_or_reference_bypasses=0,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        original_method_source_sha256=hashlib.sha256(text.encode()).hexdigest(),
        load_adapter_still_evaluated_every_microstep=True,all_physical_steps_and_modules_retained=True,
        autograd_cache_enabled=False,deployment_admitted=False)
    def static_head(self,context,action):
        stats['callbacks']+=1
        if self.training or torch.is_grad_enabled() or self.physics is reference():
            stats['training_or_reference_bypasses']+=1;stats['raw_head_evaluations']+=1
            return self.residual_head(torch.cat((context,action),-1).float())
        try:versions=(context._version,action._version,tuple(p._version for p in self.residual_head.parameters()))
        except RuntimeError:
            # An inference tensor without version counters is not silently
            # assumed immutable.
            stats['training_or_reference_bypasses']+=1;stats['raw_head_evaluations']+=1
            return self.residual_head(torch.cat((context,action),-1).float())
        if cache.get('context') is context and cache.get('action') is action and cache.get('versions')==versions:
            stats['cache_hits']+=1;return cache['value']
        value=self.residual_head(torch.cat((context,action),-1).float());stats['raw_head_evaluations']+=1
        cache.clear();cache.update(context=context,action=action,versions=versions,value=value)
        return value
    self_name='_evaluate_constant_control_residual_head'
    setattr(model,self_name,types.MethodType(static_head,model))
    text=text.replace(anchor,'raw=self.'+self_name+'(context,action)+self.residual_load_adapter(load)',1)
    namespace={};exec(compile(text,'<complete-residual-static-context-cache>','exec'),original.__globals__,namespace)
    model.predict_control_residual=types.MethodType(namespace[original.__name__],model)
    model._static_residual_context_cache_installed=True
    model._static_residual_context_cache_stats=stats
    return stats
