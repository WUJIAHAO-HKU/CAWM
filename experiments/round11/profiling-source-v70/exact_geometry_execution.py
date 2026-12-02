"""Exact device-constant reuse and captured declared CAD kinematics.

No CAD shape, state equation, contact rule, iteration, or feasibility threshold
is changed. The original reference is checked at every first device/shape
signature. Training keeps the ordinary autograd program with cached constants.
"""
import ast,inspect,textwrap,types
import numpy as np
import torch


def install(model,*,capture=True,event=None):
    physics=model.physics
    if hasattr(physics,'_exact_geometry_execution'):raise ValueError('Geometry execution already installed')
    from cuda_graph_kernel import CapturedContactKernel
    from cad_needle_physics import CADNeedleCubePhysics
    cache={};stats=dict(constant_allocations=0,constant_hits=0,captured_calls=0,
        first_signature_checks=[],neural_architecture_changed=False,physical_iterations_changed=False,
        CAD_or_constraints_changed=False,training_uses_original_autograd=True)
    original={name:getattr(physics,name) for name in ['_position_declared_tip','_position_axes_and_q','_project_positions']}

    def constant(value,like):
        if torch.is_tensor(value):raise ValueError('A dynamic Tensor cannot enter the immutable CAD-constant cache')
        array=np.asarray(value)
        if array.dtype.kind not in 'fiu' or not np.isfinite(array).all():raise ValueError('Only finite numeric CAD/position constants')
        key=(array.dtype.str,array.shape,array.tobytes(),str(like.device),like.dtype)
        if key not in cache:
            # Track mutations even when a caller is in inference_mode.
            with torch.inference_mode(False),torch.no_grad():tensor=like.new_tensor(value)
            cache[key]=(tensor,tensor._version);stats['constant_allocations']+=1
        else:stats['constant_hits']+=1
        tensor,version=cache[key]
        if tensor._version!=version:raise RuntimeError('An immutable CAD constant was modified')
        return tensor

    class ConstantCalls(ast.NodeTransformer):
        def visit_Call(self,node):
            node=self.generic_visit(node)
            if isinstance(node.func,ast.Attribute) and node.func.attr=='new_tensor':
                if len(node.args)!=1 or node.keywords:raise ValueError('Undeclared new_tensor signature')
                return ast.copy_location(ast.Call(func=ast.Name(id='_qawm_constant',ctx=ast.Load()),
                    args=[node.args[0],node.func.value],keywords=[]),node)
            return node

    cached={}
    for name,bound in original.items():
        tree=ast.fix_missing_locations(ConstantCalls().visit(ast.parse(textwrap.dedent(inspect.getsource(bound)))))
        namespace=dict(bound.__func__.__globals__);namespace['_qawm_constant']=constant
        exec(compile(tree,'<qawm-exact-static-CAD-constants:'+name+'>','exec'),namespace)
        cached[name]=types.MethodType(namespace[name],physics);setattr(physics,name,cached[name])

    def record(name,args,expected,actual):
        if torch.is_tensor(expected):expected=(expected,);actual=(actual,)
        equal=all(torch.equal(a,b) for a,b in zip(expected,actual))
        receipt=dict(method=name,batch=len(args[0]),dtype=str(args[0].dtype),device=str(args[0].device),
            all_outputs_bitwise_identical=equal)
        stats['first_signature_checks'].append(receipt)
        if event:event(receipt)
        if not equal:raise RuntimeError('Exact geometry output comparison rejected:'+str(receipt))

    if capture:
        from dataclasses import replace
        checks=set();graphs={}
        def declared_tip(state,q):
            if torch.is_grad_enabled() or not state.finger_tip_m.is_cuda:return cached['_position_declared_tip'](state,q)
            args=(state.finger_rotation_m,state.hand_position_m,q,state.finger_tip_m)
            if 'tip' not in graphs:
                template=state
                def function(rotation,hand,coordinate,like):
                    return (cached['_position_declared_tip'](replace(template,finger_rotation_m=rotation,
                        hand_position_m=hand,finger_tip_m=like),coordinate),)
                graphs['tip']=CapturedContactKernel(function,max_shapes=32)
            key=('tip',CapturedContactKernel.signature(args))
            # Run the original before capture so all declared constants exist.
            expected=original['_position_declared_tip'](state,q) if key not in checks else None
            actual=graphs['tip'](*args)[0];stats['captured_calls']+=1
            if key not in checks:record('declared_tip',args,expected,actual);checks.add(key)
            return actual
        def axes_and_q(state):
            if torch.is_grad_enabled() or not state.finger_tip_m.is_cuda:return cached['_position_axes_and_q'](state)
            args=(state.finger_tip_m,state.finger_rotation_m,state.hand_position_m,getattr(state,'finger_joint_position_m',None))
            if 'axes' not in graphs:
                template=state
                def function(tip,rotation,hand,coordinate):
                    return cached['_position_axes_and_q'](replace(template,finger_tip_m=tip,
                        finger_rotation_m=rotation,hand_position_m=hand,finger_joint_position_m=coordinate))
                graphs['axes']=CapturedContactKernel(function,max_shapes=32)
            key=('axes',CapturedContactKernel.signature(args))
            expected=original['_position_axes_and_q'](state) if key not in checks else None
            actual=graphs['axes'](*args);stats['captured_calls']+=1
            if key not in checks:record('axes_and_q',args,expected,actual);checks.add(key)
            return actual
        physics._position_declared_tip=declared_tip;physics._position_axes_and_q=axes_and_q
        old_contact=physics._finger_contact
        physics.compile_geometry=True
        def finger_contact(state):
            if torch.is_grad_enabled() or not state.object_position_m.is_cuda:return old_contact(state)
            args=(state.object_position_m,state.object_quaternion_wxyz,state.finger_tip_m,state.finger_rotation_m)
            key=('contact',CapturedContactKernel.signature(args))
            expected=CADNeedleCubePhysics._finger_contact(physics,state) if key not in checks else None
            actual=old_contact(state)
            if key not in checks:record('full_CAD_SAT',args,expected,actual);checks.add(key)
            return actual
        physics._finger_contact=finger_contact
    physics._exact_geometry_execution=stats
    return stats
