"""Fuse complete friction/normal iteration bodies, retaining every iteration."""
from pathlib import Path
import ast,copy,hashlib,types,torch

def signature(code):
    return (code.co_code,code.co_names,code.co_varnames,code.co_freevars,
        tuple(signature(x) if isinstance(x,types.CodeType) else x for x in code.co_consts))

class FusedContactIterations:
    def __init__(self,reference):
        import contact_math_kernel
        source=Path(contact_math_kernel.__file__).read_text()
        if getattr(contact_math_kernel,'_sticking_floor_candidate_v13',False):
            anchor='qualifies=touching&(~floor_physical_active)'
            assert source.count(anchor)==1
            source=source.replace(anchor,"""sticking_relative=target_velocity[:,None]+torch.cross(target_omega[:,None].expand_as(lever),lever,dim=-1)-boundary_v
        sticking_margin=(sticking_relative*normal).sum(-1)+bias
        sticking_scale=(sticking_relative.abs()*normal.abs()).sum(-1)+bias.abs()
        sticking_tol=torch.finfo(gap.dtype).eps*128*sticking_scale.clamp_min(1e-12)
        qualifies=touching&(sticking_margin[:,2:]>=-sticking_tol[:,2:]).all(-1)""")
        namespace=dict(reference.__globals__)
        factory=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='make_contact_kernel')
        original_tree=ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(factory)],type_ignores=[]))
        exec(compile(original_tree,'<verified-contact-factory-v138>','exec'),namespace)
        closure=dict(zip(reference.__code__.co_freevars,reference.__closure__))
        cfg=closure['cfg'].cell_contents
        reconstructed=namespace['make_contact_kernel'](cfg)
        if signature(reconstructed.__code__)!=signature(reference.__code__):raise RuntimeError('Original complete contact function changed')
        function=next(n for n in factory.body if isinstance(n,ast.FunctionDef) and n.name=='contact_kernel')
        floor=next(n for n in function.body if isinstance(n,ast.FunctionDef) and n.name=='floor_project')
        floor=copy.deepcopy(floor);floor.name='_iteration_floor_project'
        floor.args.args += [ast.arg(arg=x) for x in ['normal_impulse','valid_all','floor_pack','gap']]
        floor.body=[n for n in floor.body if not isinstance(n,ast.Nonlocal)]
        for n in ast.walk(floor):
            if isinstance(n,ast.Return):
                assert isinstance(n.value,ast.Tuple)
                n.value.elts.append(ast.Name(id='valid_all',ctx=ast.Load()))
        loops=[n for n in function.body if isinstance(n,ast.For) and isinstance(n.iter,ast.Call) and isinstance(n.iter.func,ast.Name) and n.iter.func.id=='range']
        assert len(loops)==2
        params=['velocity','omega','normal_impulse','tangent_impulse','valid_all','normal','lever','boundary_v',
            'bias','matrix','normal_limit','active','preload','adhesive_normal','mu','tangent_bound','qualifies',
            'floor_pack','finger_pack','gap','inv_mass','inv_inertia']
        outputs=['velocity','omega','normal_impulse','tangent_impulse','valid_all']
        class FloorCall(ast.NodeTransformer):
            def visit_Assign(self,node):
                node=self.generic_visit(node)
                if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='floor_project':
                    assert len(node.targets)==1 and isinstance(node.targets[0],ast.Tuple)
                    node.targets[0].elts.append(ast.Name(id='valid_all',ctx=ast.Store()))
                    node.value.func.id='_iteration_floor_project'
                    node.value.args += [ast.Name(id=x,ctx=ast.Load()) for x in ['normal_impulse','valid_all','floor_pack','gap']]
                return node
        helpers=[floor]
        for label,loop in zip(['friction','normal'],loops):
            body=[FloorCall().visit(copy.deepcopy(n)) for n in loop.body]
            body.append(ast.Return(value=ast.Tuple(elts=[ast.Name(id=x,ctx=ast.Load()) for x in outputs],ctx=ast.Load())))
            helpers.append(ast.FunctionDef(name='_complete_'+label+'_iteration',args=ast.arguments(posonlyargs=[],args=[ast.arg(arg=x) for x in params],kwonlyargs=[],kw_defaults=[],defaults=[]),body=body,decorator_list=[]))
        tree=ast.fix_missing_locations(ast.Module(body=helpers,type_ignores=[]))
        exec(compile(tree,'<complete-contact-iteration-functions-v138>','exec'),namespace)
        options={'triton.cudagraphs':False,'compile_threads':2,'max_autotune':False}
        self.compiled={}
        for label in ['friction','normal']:
            name='_complete_'+label+'_iteration'
            self.compiled[label]=torch.compile(namespace[name],fullgraph=True,dynamic=False,options=options)
            namespace['_compiled_'+label+'_iteration']=self.compiled[label]
        for label,loop in zip(['friction','normal'],loops):
            loop.body=[ast.Assign(targets=[ast.Tuple(elts=[ast.Name(id=x,ctx=ast.Store()) for x in outputs],ctx=ast.Store())],
                value=ast.Call(func=ast.Name(id='_compiled_'+label+'_iteration',ctx=ast.Load()),args=[ast.Name(id=x,ctx=ast.Load()) for x in params],keywords=[]))]
        tree=ast.fix_missing_locations(ast.Module(body=[factory],type_ignores=[]))
        exec(compile(tree,'<same-contact-loop-with-fused-iterations-v138>','exec'),namespace)
        self.function=namespace['make_contact_kernel'](cfg)
        from cuda_graph_kernel import CapturedContactKernel
        self.graph=CapturedContactKernel(self.function,max_shapes=32)
        self.receipt=dict(schema='qawm-complete-contact-iteration-fusion-v138',
            contact_solver_iterations=cfg.contact_solver_iterations,normal_projection_iterations=cfg.contact_normal_projection_iterations,
            original_complete_function_verified=True,iterations_removed=0,constraints_removed=0,learned_modules_removed=0,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    def __call__(self,*args):return self.graph(*args)

def install(policy):
    physics=policy.model.physics;previous=physics._mathematical_core()
    cells=dict(zip(previous.__code__.co_freevars,previous.__closure__))
    if 'raw' not in cells:raise RuntimeError('Qualified original mathematical executor required')
    reference=cells['raw'].cell_contents
    kernel=FusedContactIterations(reference);physics._iteration_fusion_enabled=False
    def execute(*args):
        if not physics._iteration_fusion_enabled:return previous(*args)
        return kernel(*args)
    physics._mathematical_core=lambda:execute
    return dict(previous=previous,kernel=kernel,receipt=kernel.receipt)
