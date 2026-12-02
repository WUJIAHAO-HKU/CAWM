"""Instance-local constant reuse and scalar synchronization reduction.

QP active-set enumeration, eigensolver, linear solve, tolerances and SQP
iteration limits remain exactly the same as the admitted v186 executor.
"""
import ast,inspect,itertools,types
import torch
import small_position_qp,rotational_position,full_support_position

def install(physics):
    original=physics._project_positions;cache={};stats=dict(constant_allocations=0,constant_hits=0,conjunctions_fused=0)
    def constant(kind,c,size,device,dtype=None):
        key=(kind,c,size,str(device),dtype)
        if key in cache:stats['constant_hits']+=1;return cache[key]
        if kind=='indices':v=torch.tensor(tuple(itertools.combinations(range(c),size)),device=device,dtype=torch.long)
        elif kind=='eye':v=torch.eye(size,device=device,dtype=dtype)
        elif kind=='mask':
            indices=constant('indices',c,size,device)
            v=torch.zeros(len(indices),c,device=device,dtype=torch.bool);v.scatter_(1,indices,True)
        else:raise ValueError(kind)
        cache[key]=v;stats['constant_allocations']+=1;return v
    def solver(reference,dimension,constraints):
        source=inspect.getsource(small_position_qp.minimum_metric_projection)
        source=source.replace('constraints>5 or dimension>4',f'constraints>{constraints} or dimension>{dimension}')
        source=source.replace('torch.isfinite(w).all() and (w>0).all()','torch.isfinite(w).all() & (w>0).all()')
        anchor='    for size in range(1,min(constraints,dimension)+1):\n'
        assert source.count(anchor)==1
        source=source.replace(anchor,anchor+'        if bool(torch.isfinite(torch.cat(costs,1)).any(1).all()):break\n')
        anchor='indices=torch.tensor(tuple(itertools.combinations(range(constraints),size)),device=A.device,dtype=torch.long)'
        assert source.count(anchor)==1;source=source.replace(anchor,"indices=_constant('indices',constraints,size,A.device)")
        source=source.replace('torch.eye(size,device=A.device,dtype=gram.dtype)',"_constant('eye',constraints,size,A.device,gram.dtype)")
        anchor='mask=torch.zeros(len(indices),constraints,device=A.device,dtype=torch.bool);mask.scatter_(1,indices,True);masks.append(mask[None].expand(batch,-1,-1))'
        assert source.count(anchor)==1
        source=source.replace(anchor,"mask=_constant('mask',constraints,size,A.device);masks.append(mask[None].expand(batch,-1,-1))")
        namespace=dict(reference.__globals__,_constant=constant)
        exec(compile(source,'<cached-exact-position-QP-v201>','exec'),namespace)
        return namespace[reference.__name__]
    fast7=solver(rotational_position.project7,7,5)
    fast13=solver(full_support_position.full.__globals__['project7'],7,13)
    class Fuse(ast.NodeTransformer):
        def visit_Call(self,node):
            self.generic_visit(node)
            if isinstance(node.func,ast.Name) and node.func.id=='bool' and len(node.args)==1 and isinstance(node.args[0],ast.BoolOp) and isinstance(node.args[0].op,ast.And):
                values=node.args[0].values;value=values[0]
                for x in values[1:]:value=ast.BinOp(left=value,op=ast.BitAnd(),right=x)
                node.args[0]=value;stats['conjunctions_fused']+=1
            return node
    def method(source,namespace,solver):
        tree=ast.fix_missing_locations(Fuse().visit(ast.parse(source)))
        scope=dict(namespace,project7=solver)
        exec(compile(tree,'<position-conjunction-fused-v201>','exec'),scope)
        return types.MethodType(scope['RotationalPosition']._project_positions,physics)
    first=method(inspect.getsource(rotational_position.RotationalPosition),rotational_position.__dict__,fast7)
    fallback=method(full_support_position.source,full_support_position.full.__globals__,fast13)
    assert stats['conjunctions_fused']==2
    def project(state):
        if torch.is_grad_enabled():return original(state)
        old=physics.last_position_audit;result=first(state)
        if bool((physics._gaps_complete(result)[0]>=-physics.position_specification.geometry_tolerance_m).all()):return result
        physics.last_position_audit=old;result=fallback(state)
        physics.last_position_audit['all_support_vertices_fallback']=True
        return result
    physics._project_positions=project;physics._position_cache_v201=stats
    return stats
