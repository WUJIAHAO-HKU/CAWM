"""Checked CUDA-graph backend using the unchanged reference tensor program."""
import json
from pathlib import Path
import torch
from raw_graph_ad import CanonicalGraphAD


class CanonicalBackend:
    def __init__(self,physics,output):
        from contact_math_kernel import make_contact_kernel
        from cuda_graph_kernel import CapturedContactKernel
        self.physics=physics;self.reference=make_contact_kernel(physics.cfg)
        self.output=Path(output);self.handles={};self.receipts={};self.calls=0;self.fallback_calls=0
        self.inference=CapturedContactKernel(self.reference,max_shapes=32)

    def snapshot(self):
        return dict(backend='canonical-tensor-CUDAgraph-recomputed-autograd-v2',calls=self.calls,
            reference_fallback_calls=self.fallback_calls,checks=self.receipts,
            fused_algebra=False,neural_architecture_changed=False,physical_iterations_changed=False,
            recurrent_backward='Saved inputs replayed before each captured backward; per-call input/output/gradient storage owned')

    def save(self):
        self.output.mkdir(parents=True,exist_ok=True)
        p=self.output/'CANONICAL_BACKEND.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(self.snapshot(),indent=2));q.replace(p)

    @staticmethod
    def leaves(args):
        return tuple(v.detach().clone().requires_grad_(True) if torch.is_tensor(v) and v.is_floating_point()
                     else v.detach().clone() if torch.is_tensor(v) else v for v in args)

    def __call__(self,*args):
        self.calls+=1;grad=torch.is_grad_enabled();key=str((len(args[0]),args[-1],grad))
        if key not in self.handles:
            self.handles[key]=CanonicalGraphAD(self.reference,args[-1]) if grad else self.inference
        candidate=self.handles[key]
        if key not in self.receipts:
            record=dict(accepted=False,batch=len(args[0]),dt=args[-1],grad_enabled=grad)
            try:
                if grad:
                    left,right=self.leaves(args),self.leaves(args)
                    a,b=self.reference(*left),candidate(*right)
                    def objective(values):
                        total=values[0].sum()*0
                        for index,value in enumerate(values):
                            if not value.is_floating_point():continue
                            scale=(2*self.physics.cfg.cube_half_side_m) if index==1 else (1/self.physics.cfg.mass_kg) if index in (2,3,9) else 1.
                            weight=torch.linspace(.25,1.,value.numel(),device=value.device,dtype=value.dtype).reshape(value.shape)
                            total=total+(value*weight).sum()*scale
                        return total
                    la=[v for v in left if torch.is_tensor(v) and v.requires_grad]
                    lb=[v for v in right if torch.is_tensor(v) and v.requires_grad]
                    ga=torch.autograd.grad(objective(a),la,allow_unused=True)
                    gb=torch.autograd.grad(objective(b),lb,allow_unused=True)
                    backward=True;error=[]
                    for x,y,ix,iy in zip(ga,gb,la,lb):
                        x=torch.zeros_like(ix) if x is None else x;y=torch.zeros_like(iy) if y is None else y
                        backward=backward and bool(torch.isfinite(x).all() and torch.isfinite(y).all() and torch.allclose(x,y,rtol=2e-3,atol=2e-5))
                        error.append(float((x-y).abs().max()))
                    record.update(VJP_equal=backward,VJP_error_by_input=error)
                else:
                    a,b=self.reference(*args),candidate(*args);record['VJP_equal']=True
                record['forward_identical']=all(torch.equal(x,y) for x,y in zip(a,b))
                record['accepted']=bool(record['forward_identical'] and record['VJP_equal'])
            except Exception as error:
                record['capture_or_comparison_error']=repr(error)
            self.receipts[key]=record;self.save()
        if self.receipts[key]['accepted']:
            return candidate(*args)
        self.fallback_calls+=1
        return self.reference(*args)
