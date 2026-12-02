"""Reference-checked replay-safe autograd for the unchanged CAD geometry.

Each new CUDA shape is checked against its actual eager forward and VJP.
Unaccepted signatures keep the eager implementation. Geometry states, contact
selection, solver iterations, horizons and constraint tests are unmodified.
"""
from dataclasses import replace
import torch


def install(model,*,event=None):
    from raw_graph_ad import CanonicalGraphAD
    physics=model.physics
    if hasattr(physics,'_exact_geometry_AD'):raise ValueError('Geometry AD backend already installed')
    originals={name:getattr(physics,name) for name in ['_vertices','_finger_contact','_position_declared_tip','_position_axes_and_q']}
    geometry_reference=physics._geometry_reference
    handles={};checks={}
    stats=dict(calls=0,accepted_calls=0,reference_fallback_calls=0,checks=checks,
        arithmetic_reassociated=False,physical_iterations_changed=False,
        constraints_or_neural_parameters_changed=False,
        replay='Existing replay-safe CanonicalGraphAD; each backward restores its own saved inputs',
        capture_tag='Fixed0 interface token only; not a physical timestep')

    def signature(name,args):
        return str((name,tuple((tuple(v.shape),str(v.dtype),str(v.device)) for v in args)))
    def objective(outputs,scales):
        value=outputs[0].sum()*0
        for out,scale in zip(outputs,scales):
            weight=torch.linspace(.25,1.,out.numel(),device=out.device,dtype=out.dtype).reshape_as(out)
            value=value+(out*weight).sum()*scale
        return value
    def call(name,args,eager,pure,scales):
        if not torch.is_grad_enabled() or not all(v.is_cuda for v in args):return eager(*args)
        key=signature(name,args);stats['calls']+=1
        if key not in handles:
            def program(*values):return pure(*values[:-1])
            handles[key]=CanonicalGraphAD(program,0.)
        candidate=handles[key]
        if key not in checks:
            record=dict(method=name,batch=len(args[0]),forward_bitwise_equal=False,VJP_accepted=False,accepted=False)
            try:
                left=tuple(v.detach().clone().requires_grad_(True) for v in args)
                right=tuple(v.detach().clone().requires_grad_(True) for v in args)
                a=eager(*left);b=candidate(*right,0.)
                forward=len(a)==len(b) and all(torch.equal(x,y) for x,y in zip(a,b))
                ga=torch.autograd.grad(objective(a,scales),left,allow_unused=True)
                gb=torch.autograd.grad(objective(b,scales),right,allow_unused=True)
                errors=[];accepted=True
                for x,y,ix,iy in zip(ga,gb,left,right):
                    xx=torch.zeros_like(ix) if x is None else x
                    yy=torch.zeros_like(iy) if y is None else y
                    ok=bool(torch.isfinite(xx).all() and torch.isfinite(yy).all() and torch.allclose(xx,yy,rtol=2e-3,atol=2e-5))
                    errors.append(dict(max_absolute_error=float((xx-yy).abs().max()),accepted=ok,
                        reference_unused=x is None,candidate_unused=y is None));accepted=accepted and ok
                record.update(forward_bitwise_equal=forward,VJP_accepted=accepted,VJP_errors=errors,accepted=forward and accepted)
            except Exception as error:
                record['capture_or_comparison_error']=repr(error)
            checks[key]=record
            if event:event(record)
        if checks[key]['accepted']:
            stats['accepted_calls']+=1;return candidate(*args,0.)
        stats['reference_fallback_calls']+=1;return eager(*args)

    def vertices(state):
        if not torch.is_grad_enabled() or not state.object_position_m.is_cuda:return originals['_vertices'](state)
        template=state.detach()
        def eager(position,quaternion):
            return originals['_vertices'](replace(state,object_position_m=position,object_quaternion_wxyz=quaternion))
        def pure(position,quaternion):
            return geometry_reference._vertices(replace(template,object_position_m=position,object_quaternion_wxyz=quaternion))
        side=2*physics.cfg.cube_half_side_m
        return call('vertices',(state.object_position_m,state.object_quaternion_wxyz),eager,pure,(1/side,1/side))

    def contact(state):
        if not torch.is_grad_enabled() or not state.object_position_m.is_cuda:return originals['_finger_contact'](state)
        template=state.detach()
        def eager(position,quaternion,tips,rotations):
            return originals['_finger_contact'](replace(state,object_position_m=position,
                object_quaternion_wxyz=quaternion,finger_tip_m=tips,finger_rotation_m=rotations))
        def pure(position,quaternion,tips,rotations):
            return geometry_reference._finger_contact(replace(template,object_position_m=position,
                object_quaternion_wxyz=quaternion,finger_tip_m=tips,finger_rotation_m=rotations))
        side=2*physics.cfg.cube_half_side_m
        return call('CAD_SAT',(state.object_position_m,state.object_quaternion_wxyz,state.finger_tip_m,state.finger_rotation_m),
            eager,pure,(1/side,1.,1/side))

    def tip(state,q):
        if not torch.is_grad_enabled() or not state.finger_tip_m.is_cuda:return originals['_position_declared_tip'](state,q)
        # The original method reads finger_tip only for its dtype. This dtype
        # is part of the public physical-state contract, never a new input.
        if state.finger_tip_m.dtype!=q.dtype:return originals['_position_declared_tip'](state,q)
        template=state.detach()
        def eager(rotation,hand,coordinate):
            return (originals['_position_declared_tip'](replace(state,finger_rotation_m=rotation,hand_position_m=hand),coordinate),)
        def pure(rotation,hand,coordinate):
            return (originals['_position_declared_tip'](replace(template,finger_rotation_m=rotation,hand_position_m=hand),coordinate),)
        return call('declared_tip',(state.finger_rotation_m,state.hand_position_m,q),eager,pure,(1/(2*physics.cfg.cube_half_side_m),))[0]

    def axes(state):
        if not torch.is_grad_enabled() or not state.finger_tip_m.is_cuda:return originals['_position_axes_and_q'](state)
        coordinate=getattr(state,'finger_joint_position_m',None)
        template=state.detach()
        if coordinate is None:
            args=(state.finger_tip_m,state.finger_rotation_m,state.hand_position_m)
            def eager(tips,rotation,hand):
                return originals['_position_axes_and_q'](replace(state,finger_tip_m=tips,
                    finger_rotation_m=rotation,hand_position_m=hand,finger_joint_position_m=None))
            def pure(tips,rotation,hand):
                return originals['_position_axes_and_q'](replace(template,finger_tip_m=tips,
                    finger_rotation_m=rotation,hand_position_m=hand,finger_joint_position_m=None))
            name='axes_inferred_q'
        else:
            args=(state.finger_tip_m,state.finger_rotation_m,state.hand_position_m,coordinate)
            def eager(tips,rotation,hand,coordinate):
                return originals['_position_axes_and_q'](replace(state,finger_tip_m=tips,
                    finger_rotation_m=rotation,hand_position_m=hand,finger_joint_position_m=coordinate))
            def pure(tips,rotation,hand,coordinate):
                return originals['_position_axes_and_q'](replace(template,finger_tip_m=tips,
                    finger_rotation_m=rotation,hand_position_m=hand,finger_joint_position_m=coordinate))
            name='axes_public_q'
        scale=1/(2*physics.cfg.cube_half_side_m)
        return call(name,args,eager,pure,(1.,scale,scale))

    physics._vertices=vertices;physics._finger_contact=contact
    physics._position_declared_tip=tip;physics._position_axes_and_q=axes
    physics._exact_geometry_AD=stats
    return stats
