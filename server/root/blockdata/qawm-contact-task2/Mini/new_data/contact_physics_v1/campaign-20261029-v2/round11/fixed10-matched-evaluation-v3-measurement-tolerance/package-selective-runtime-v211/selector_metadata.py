"""Cache selectors and transfer their unchanged decision/diagnostics together.

The swept-contact comparison still runs with the original tensor arithmetic.
Only the boolean decision and already-existing diagnostics share a host copy.
"""
import inspect,textwrap,types
import predictor_substep_candidate as resolution

def build(physics,near_substep_s):
 owner=next(c for c in type(physics).__mro__ if c.__module__=='cad_contact_physics' and 'step' in c.__dict__)
 resolution.install(physics,.0005)
 original=resolution._ORIGINALS[owner]
 source=textwrap.dedent(inspect.getsource(original))
 anchor="""    fine=bool((gap.amin(1)-bound<=c.contact_gate_m).any())
    self.last_step_diagnostic=dict(mode='near500us' if fine else 'far10ms',
        maximum_substep_s=.0005 if fine else .01,swept_bound_m=bound.detach().tolist(),
        initial_finger_gap_m=gap.detach().tolist(),scope='numerical transition diagnostic, not policy latency')"""
 replacement="""    near_rows=(gap.amin(1)-bound<=c.contact_gate_m)
    summary=torch.cat((near_rows[:,None].to(bound.dtype),bound[:,None],gap),1).detach().cpu().tolist()
    fine=any(row[0]!=0 for row in summary)
    self.last_step_diagnostic=dict(mode='near500us' if fine else 'far10ms',
        maximum_substep_s=.0005 if fine else .01,swept_bound_m=[row[1] for row in summary],
        initial_finger_gap_m=[row[2:] for row in summary],scope='numerical transition diagnostic, not policy latency')"""
 assert source.count(anchor)==1,'Frozen swept-contact selector changed'
 # Compiling a standalone function does not create the original __class__
 # closure required by zero-argument super(). Keep the same MRO target.
 source=source.replace('super().step(', 'super(_selector_class,self).step(')
 namespace=dict(original.__globals__,_selector_class=owner)
 exec(compile(source,'<batched-contact-selector-metadata-v204>','exec'),namespace)
 fn=namespace['step'];selectors={}
 for dt in [near_substep_s,.0005]:
  resolution.install(physics,dt);policy=dict(physics.integration_policy)
  constants=tuple(dt if type(v) is float and v==.0005 else 'near'+str(round(dt*1e6))+'us' if v=='near500us' else v for v in fn.__code__.co_consts)
  code=fn.__code__.replace(co_consts=constants)
  replacement=types.FunctionType(code,fn.__globals__,fn.__name__,fn.__defaults__,fn.__closure__)
  selectors[dt]=(replacement,policy)
 return owner,selectors
