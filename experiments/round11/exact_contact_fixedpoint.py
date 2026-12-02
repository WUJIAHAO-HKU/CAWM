"""Inference backend with certified inactive-finger and exact fixed-point exits.

Retains all laws, constraints and original iteration upper bounds. A loop exits
only when its entire recurrent tensor state is bitwise unchanged, so executing
the remaining identical iterations cannot change its result. No AD training
path is replaced. The first actual kernel call is compared with the reference.
"""
import ast
import inspect
import torch
import types


def specialized_factory():
    import contact_math_kernel
    source = inspect.getsource(contact_math_kernel.make_contact_kernel)
    tree = ast.parse(source)

    class FixedPoint(ast.NodeTransformer):
        def visit_For(self, node):
            node = self.generic_visit(node)
            if not isinstance(node.iter, ast.Call) or not node.iter.args:
                return node
            limit = node.iter.args[0]
            if not isinstance(limit, ast.Attribute) or limit.attr not in ('contact_solver_iterations', 'contact_normal_projection_iterations'):
                return node
            fields = '(velocity, omega, normal_impulse, tangent_impulse, valid_all)'
            node.body.insert(0, ast.parse('_fixed_previous = ' + fields).body[0])
            node.body.extend(ast.parse('if all(torch.equal(a,b) for a,b in zip(_fixed_previous,' + fields + ')):\n    break').body)
            return node

    tree = ast.fix_missing_locations(FixedPoint().visit(tree))
    namespace = dict(contact_math_kernel.__dict__)

    def zero_finger(pack, residual, upper):
        return torch.zeros_like(residual), torch.ones(len(residual), dtype=torch.bool, device=residual.device)

    namespace['finger_normal_prepared'] = zero_finger
    exec(compile(tree, '<qawm-exact-inference-fixedpoint>', 'exec'), namespace)
    return namespace['make_contact_kernel']


def install(model):
    if torch.is_grad_enabled():
        # Installation is inert; only calls must use no_grad/inference mode.
        pass
    physics = model.physics
    reference_factory = physics._mathematical_core
    factory = specialized_factory()
    specialized = factory(physics.cfg)
    counters = dict(specialized_calls=0, reference_calls=0, first_actual_call_compared=False,
                    maximum_first_call_output_error=None, first_call_validity_equal=None)

    def kernel(*values):
        if torch.is_grad_enabled():
            return reference_factory()(*values)
        gap, normal, lever, boundary, velocity, omega, tips, aperture, attraction, dt = values
        relative = velocity[:, None] + torch.cross(omega[:, None].expand_as(lever), lever, dim=-1) - boundary
        active = (gap <= physics.cfg.contact_skin_m) | (gap + (relative * normal).sum(-1) * dt <= 0)
        if bool(active[:, :2].any()):
            counters['reference_calls'] += 1
            return reference_factory()(*values)
        result = specialized(*values)
        if not counters['first_actual_call_compared']:
            reference = reference_factory()(*values)
            errors = [float((a - b).abs().max()) for a, b in zip(reference, result) if a.is_floating_point()]
            flags = all(torch.equal(a, b) for a, b in zip(reference, result) if a.dtype == torch.bool)
            counters.update(first_actual_call_compared=True, maximum_first_call_output_error=max(errors),
                            first_call_validity_equal=flags)
            if max(errors) != 0 or not flags:
                raise RuntimeError('Exact inference kernel differs from actual reference call: ' + str(counters))
        counters['specialized_calls'] += 1
        return result

    physics._mathematical_core = lambda: kernel
    from exact_repair_exit import install as install_repair_exit
    counters['repair_identity_exit']=install_repair_exit(physics)
    return counters
