"""Canonical tensor arithmetic with replay-safe CUDA-graph autograd.

The tensor program is not fused or algebraically rewritten. Every backward
replays its own saved inputs before using the captured backward graph, so
recurrent uses cannot accidentally differentiate the final invocation's state.
"""
import torch


class _Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx,handle,*values):
        ctx.handle=handle;ctx.set_materialize_grads(False)
        ctx.save_for_backward(*(v.detach().clone() for v in values))
        with torch.enable_grad():out=handle.graphed(*values)
        return tuple(v.detach().clone() for v in out)

    @staticmethod
    def backward(ctx,*cotangents):
        with torch.enable_grad():
            values=tuple(v.detach().requires_grad_(True) for v in ctx.saved_tensors)
            # Regenerate the activation workspace for THIS recurrent call.
            outputs=ctx.handle.graphed(*values)
            selected=[];weights=[]
            for value,gradient in zip(outputs,cotangents):
                if value.requires_grad:
                    selected.append(value)
                    weights.append(torch.zeros_like(value) if gradient is None else gradient.detach().contiguous())
            gradients=torch.autograd.grad(selected,values,weights,allow_unused=True)
        return (None,*(None if g is None else g.detach().clone() for g in gradients))


class CanonicalGraphAD:
    def __init__(self,function,dt):
        self.reference=function;self.dt=dt;self.graphed=None;self.calls=0

    def __call__(self,*args):
        if args[-1]!=self.dt:raise ValueError('Fixed graph timestep signature changed')
        if not torch.is_grad_enabled():return self.reference(*args)
        values=[]
        for v in args[:-1]:
            if not torch.is_tensor(v) or not v.is_floating_point() or not v.is_cuda:
                raise ValueError('Canonical contact AD graph requires nine CUDA floating tensors')
            v=v.contiguous()
            if not v.requires_grad:v=v.detach().requires_grad_(True)
            values.append(v)
        if self.graphed is None:
            owned=tuple(v.detach().clone().requires_grad_(True) for v in values)
            def function(*items):return self.reference(*items,self.dt)
            # Fill immutable constants outside capture. No RNG or NN parameters.
            function(*owned)
            self.graphed=torch.cuda.make_graphed_callables(function,owned,
                num_warmup_iters=2,allow_unused_input=True)
        self.calls+=1
        return _Replay.apply(self,*values)
