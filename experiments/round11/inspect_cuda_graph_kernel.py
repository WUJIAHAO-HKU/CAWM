"""Shape-specific inference capture of a pure Tensor contact-math function.

Inputs are copied into owned static buffers. Outputs are cloned by the caller
before the next invocation. No contact condition or numerical iteration is
removed. One instance belongs to one sequential planner, never two threads.
"""
import torch


class CapturedContactKernel:
    def __init__(self,function,max_shapes=8):
        self.function=function;self.max_shapes=max_shapes;self.entries={}

    @staticmethod
    def signature(args):
        return tuple((tuple(v.shape),v.dtype,v.device) if torch.is_tensor(v) else ('constant',v) for v in args)

    def __call__(self,*args):
        if torch.is_grad_enabled():raise RuntimeError('CUDA graph contact kernel is inference-only')
        if not all(not torch.is_tensor(v) or v.is_cuda for v in args):raise ValueError('CUDA Tensor inputs required')
        key=self.signature(args)
        if key not in self.entries:
            if len(self.entries)>=self.max_shapes:raise RuntimeError('Too many capture shapes for one planner instance')
            owned=tuple(v.detach().contiguous().clone() if torch.is_tensor(v) else v for v in args)
            stream=torch.cuda.Stream(device=owned[0].device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):self.function(*owned)
            torch.cuda.current_stream().wait_stream(stream)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):outputs=self.function(*owned)
            self.entries[key]=(owned,graph,outputs)
        owned,graph,outputs=self.entries[key]
        for source,target in zip(args,owned):
            if torch.is_tensor(source):target.copy_(source)
        graph.replay()
        # Output lifetime is explicit here as well as in the drop-in adapter;
        # retained H-step trajectories cannot alias graph-owned workspaces.
        return tuple(value.clone() for value in outputs)
