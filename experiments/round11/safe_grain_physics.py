"""Reference-checked QP fusion, retaining FP32 recurrence boundaries.

Only the existing small QPs are compiled. The outer 16+24 iterations stay in
the original tensor program. If an actual forward/VJP comparison or compiler
fails, that signature uses the unchanged reference rather than stopping the
scientific trainer or accepting a numerically different optimized result.
"""
import json
from pathlib import Path
import types
import torch


class SafeGrainPhysics:
    def __init__(self,physics,output):
        import contact_math_kernel as math
        self.physics=physics;self.output=Path(output);self.reference=math.make_contact_kernel(physics.cfg)
        self.receipts={};self.calls=0;self.reference_calls=0
        namespace=dict(math.__dict__)
        for name in ('prepare_floor_geometry','floor_normal_prepared','prepare_finger_geometry','finger_normal_prepared','implicit_drive'):
            namespace[name]=torch.compile(namespace[name],backend='inductor',fullgraph=True,dynamic=False,
                                         options={'triton.cudagraphs':False})
        factory=types.FunctionType(math.make_contact_kernel.__code__,namespace,'make_reference_grain_kernel')
        self.optimized=factory(physics.cfg)
        from cuda_graph_kernel import CapturedContactKernel
        self.inference=CapturedContactKernel(self.optimized,max_shapes=32)
        self.reference_inference=CapturedContactKernel(self.reference,max_shapes=32)

    def snapshot(self):
        return dict(backend='reference-checked-small-QP-fusion-v1',calls=self.calls,reference_calls=self.reference_calls,
                    signature_checks=self.receipts,neural_parameters_registered=0,
                    physical_recurrence_iterations_unchanged=True,reference_fallback_enabled=True)

    def save(self):
        self.output.mkdir(parents=True,exist_ok=True)
        p=self.output/'SAFE_QP_BACKEND.json';q=p.with_suffix('.tmp')
        q.write_text(json.dumps(self.snapshot(),indent=2));q.replace(p)

    @staticmethod
    def clone(values):
        return tuple(v.detach().clone().requires_grad_(True) if torch.is_tensor(v) and v.is_floating_point()
                     else v.detach().clone() if torch.is_tensor(v) else v for v in values)

    def __call__(self,*values):
        self.calls+=1
        grad=torch.is_grad_enabled()
        key=str((values[0].shape[0],values[-1],grad))
        if key not in self.receipts:
            # Prewarm the original immutable constant cache before tracing.
            expected=self.reference(*values)
            record=dict(accepted=False,grad_enabled=grad,batch=len(values[0]),dt=values[-1])
            try:
                observed=self.optimized(*values)
                record['forward_allclose']=all(torch.allclose(a,b,rtol=2e-5,atol=1e-10) for a,b in zip(expected,observed) if a.is_floating_point())
                record['validity_identical']=all(torch.equal(a,b) for a,b in zip(expected,observed) if a.dtype==torch.bool)
                record['maximum_error_by_output']=[float((a-b).abs().max()) for a,b in zip(expected,observed) if a.is_floating_point()]
                backward=True
                if grad:
                    left,right=self.clone(values),self.clone(values)
                    a,b=self.reference(*left),self.optimized(*right)
                    def objective(result):
                        return result[0].sum()+result[1].sum()*(2*self.physics.cfg.cube_half_side_m)
                    la=[v for v in left if torch.is_tensor(v) and v.requires_grad]
                    lb=[v for v in right if torch.is_tensor(v) and v.requires_grad]
                    ga=torch.autograd.grad(objective(a),la,allow_unused=True)
                    gb=torch.autograd.grad(objective(b),lb,allow_unused=True)
                    for x,y,ix,iy in zip(ga,gb,la,lb):
                        x=torch.zeros_like(ix) if x is None else x;y=torch.zeros_like(iy) if y is None else y
                        backward=backward and bool(torch.isfinite(x).all() and torch.isfinite(y).all() and torch.allclose(x,y,rtol=2e-3,atol=2e-5))
                record['VJP_equal']=backward
                record['accepted']=bool(record['forward_allclose'] and record['validity_identical'] and backward)
            except Exception as error:
                record['compiler_or_comparison_error']=repr(error)
            self.receipts[key]=record;self.save()
            if not record['accepted']:
                self.reference_calls+=1
                return expected
            return observed
        if not self.receipts[key]['accepted']:
            self.reference_calls+=1
            return self.reference(*values) if grad else self.reference_inference(*values)
        try:return self.optimized(*values) if grad else self.inference(*values)
        except Exception as error:
            self.receipts[key].update(accepted=False,late_compiler_error=repr(error));self.save()
            self.reference_calls+=1;return self.reference(*values)
