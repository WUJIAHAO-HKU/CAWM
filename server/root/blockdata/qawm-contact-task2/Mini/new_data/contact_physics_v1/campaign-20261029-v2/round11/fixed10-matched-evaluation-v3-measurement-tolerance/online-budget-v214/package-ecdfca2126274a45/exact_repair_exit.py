"""Inference-only exit from identity iterations of the complete repair solver."""
import ast
import inspect
import torch


def make_exact_repair(cfg):
    import coupled_repair
    tree=ast.parse(inspect.getsource(coupled_repair.make_repair_kernel))
    class IdentityExit(ast.NodeTransformer):
        def visit_For(self,node):
            node=self.generic_visit(node)
            if (isinstance(node.iter,ast.Call) and isinstance(node.iter.func,ast.Name)
                and node.iter.func.id=='range' and len(node.iter.args)==1
                and isinstance(node.iter.args[0],ast.Constant) and node.iter.args[0].value==64):
                node.body.insert(0,ast.parse('if bool(done.all()):\n    break').body[0])
            return node
    namespace=dict(coupled_repair.__dict__)
    tree=ast.fix_missing_locations(IdentityExit().visit(tree))
    exec(compile(tree,'<complete-repair-identity-exit>','exec'),namespace)
    return namespace['make_repair_kernel'](cfg)


def install(physics,enable_training=False,comparison_callback=None):
    from coupled_repair import make_repair_kernel
    raw=make_repair_kernel(physics.cfg);optimized=make_exact_repair(physics.cfg)
    original=physics._repair_mathematical_core
    stats=dict(calls=0,first_actual_comparison=None,iteration_upper_bound=64,
               condition='All rows done; remaining original masked iterations are identities',
               constraints_removed=False,training_math_changed=False,
               training_execution_enabled=enable_training,actual_AD_comparison=None)
    def call(*values):
        if torch.is_grad_enabled() and not enable_training:return original()(*values)
        if torch.is_grad_enabled() and stats['actual_AD_comparison'] is None:
            def clone():
                return tuple(v.detach().clone().requires_grad_(True) if torch.is_tensor(v) and v.is_floating_point()
                             else v.detach().clone() if torch.is_tensor(v) else v for v in values)
            left,right=clone(),clone()
            a,b=raw(*left),optimized(*right)
            equal=all(torch.equal(x,y) for x,y in zip(a,b))
            def objective(outputs):
                return outputs[0].sum()+outputs[1].sum()*(2*physics.cfg.cube_half_side_m)+(outputs[2].sum()+outputs[3].sum())/physics.cfg.mass_kg
            la=[v for v in left if torch.is_tensor(v) and v.requires_grad]
            lb=[v for v in right if torch.is_tensor(v) and v.requires_grad]
            ga=torch.autograd.grad(objective(a),la,allow_unused=True)
            gb=torch.autograd.grad(objective(b),lb,allow_unused=True)
            derivative=True
            for x,y,ix,iy in zip(ga,gb,la,lb):
                x=torch.zeros_like(ix) if x is None else x
                y=torch.zeros_like(iy) if y is None else y
                derivative=derivative and bool(torch.isfinite(x).all() and torch.isfinite(y).all() and torch.allclose(x,y,rtol=2e-3,atol=2e-5))
            stats['actual_AD_comparison']=dict(all_outputs_identical=equal,input_VJPs_equal=derivative,
                scope='First actual repair call; independent cloned input leaves; no NN optimizer update in comparison')
            stats['first_actual_comparison']=dict(all_outputs_identical=equal,scope='Independent cloned actual inputs')
            if comparison_callback:comparison_callback(stats['actual_AD_comparison'])
            if not (equal and derivative):raise RuntimeError('Actual repair derivative comparison failed')
        result=optimized(*values)
        if stats['first_actual_comparison'] is None:
            reference=raw(*values)
            equal=all(torch.equal(left,right) for left,right in zip(reference,result))
            stats['first_actual_comparison']=dict(all_outputs_identical=equal)
            if not equal:raise RuntimeError('Repair identity exit differs from first actual reference')
        stats['calls']+=1
        return result
    physics._repair_mathematical_core=lambda:call
    return stats
