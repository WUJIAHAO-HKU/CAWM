"""Run an unchanged full trainer with AOT physics and measured AD equivalence.

Only the mathematical kernel backend is replaced. Every full task loss, model
module, optimizer, contact constraint, substep and iteration bound is retained.
Actual full optimizer commits remain the trainer's authority.
"""
import hashlib
import json
import os
from pathlib import Path
import random
import runpy
import sys

LAUNCHER_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

BASE=Path('/opt/qawm-contact')
SOURCE=BASE/'round11/matched-contact-campaign-v3/source'
RUNTIME=BASE/'round5/integrated-release-v6'
ADAPTER=BASE/'round7/training-aot-b4-candidate-v1'
os.environ.update(CC=str(BASE/'toolchains/gcc9-ubuntu20-v1/cc'),
                  TORCHINDUCTOR_CACHE_DIR=str(BASE/'round8/aot-first-commit-gate-v1/gate/inductor-cache'),
                  TORCHINDUCTOR_COMPILE_THREADS='1')
sys.path[:0]=[str(SOURCE),str(RUNTIME),str(BASE/'source-v4-kernel5'),str(ADAPTER)]
import torch
import integrated_entry
from aot_b4_adapter import install_stable_aot_b4

entry=Path(sys.argv[1]);arguments=sys.argv[2:]
# run_path does not add a script's directory to sys.path. QAT's protocol,
# profiles and objectives live beside its entry point, not beside this wrapper.
sys.path.insert(0,str(entry.resolve().parent))
output=Path(arguments[arguments.index('--output')+1])
original_prepare=integrated_entry.prepare_integrated_model
original_save=torch.save
handles=[]


def prepare(model,*args,**kwargs):
    result=original_prepare(model,*args,**kwargs)
    parameters=[(n,id(p),tuple(p.shape)) for n,p in model.named_parameters()]
    raw_factory=model.physics._mathematical_core
    handle=install_stable_aot_b4(model)
    if parameters!=[(n,id(p),tuple(p.shape)) for n,p in model.named_parameters()]:
        raise RuntimeError('Backend changed the complete model parameter inventory')
    compiled_factory=model.physics._mathematical_core
    state=dict(kernel_AD_comparison=None,inference_kernel_comparison=None,
               parameters_registered=0,architecture_changed=False)
    from exact_repair_exit import install as install_repair_exit
    def repair_comparison(record):
        output.mkdir(parents=True,exist_ok=True)
        (output/'REPAIR_AD_EQUIVALENCE.json').write_text(json.dumps(record,indent=2))
    state['repair_identity_exit']=install_repair_exit(model.physics,enable_training=True,
                                                    comparison_callback=repair_comparison)
    handles.append((handle,state))
    inference=None

    def call(*values):
        nonlocal inference
        if not torch.is_grad_enabled() and values[0].is_cuda:
            # Frozen QAT teachers/calibration have no AD graph. Replaying the
            # very same complete tensor kernel avoids eager tiny-op launches.
            if inference is None:
                from cuda_graph_kernel import CapturedContactKernel
                fused=torch.compile(raw_factory(),backend='inductor',fullgraph=True,dynamic=False,
                                    options={'triton.cudagraphs':False})
                inference=CapturedContactKernel(fused)
            if state['inference_kernel_comparison'] is None:
                expected=raw_factory()(*values)
                observed=inference(*values)
                close=all(torch.allclose(x,y,rtol=2e-5,atol=1e-10) for x,y in zip(expected,observed) if x.is_floating_point())
                flags=all(torch.equal(x,y) for x,y in zip(expected,observed) if x.dtype==torch.bool)
                state['inference_kernel_comparison']=dict(forward=bool(close),validity_flags_identical=flags)
                if not (close and flags):raise RuntimeError('Inference CUDAgraph comparison failed')
                return observed
            return inference(*values)
        kernel=compiled_factory()
        old_random=random.getstate()
        def evaluated(items):
            if kernel.compiled is None:
                try:
                    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                        return kernel(*items)
                finally:random.setstate(old_random)
            return kernel(*items)
        if (state['kernel_AD_comparison'] is None and torch.is_grad_enabled()
            and values[0].shape[0]==4 and values[-1]==.0005):
            def clone(items):
                return tuple(v.detach().clone().requires_grad_(True) if torch.is_tensor(v) and v.is_floating_point()
                             else v.detach().clone() if torch.is_tensor(v) else v for v in items)
            left,right=clone(values),clone(values)
            a=raw_factory()(*left);b=evaluated(right)
            flags=all(torch.equal(x,y) for x,y in zip(a,b) if x.dtype==torch.bool)
            forward=all(torch.allclose(x,y,rtol=2e-5,atol=1e-10) for x,y in zip(a,b) if x.is_floating_point())
            def objective(outputs):
                return outputs[0].sum()+outputs[1].sum()*(2*model.cfg.cube_half_side_m)
            floating_left=[v for v in left if torch.is_tensor(v) and v.requires_grad]
            floating_right=[v for v in right if torch.is_tensor(v) and v.requires_grad]
            ga=torch.autograd.grad(objective(a),floating_left,allow_unused=True)
            gb=torch.autograd.grad(objective(b),floating_right,allow_unused=True)
            backward=all((x is None and y is None) or (x is not None and y is not None and
                torch.isfinite(x).all() and torch.isfinite(y).all() and torch.allclose(x,y,rtol=2e-3,atol=2e-5)) for x,y in zip(ga,gb))
            state['kernel_AD_comparison']=dict(forward=bool(forward),backward=bool(backward),validity_flags_identical=flags,
                scope='First actual B4/500us physics call; independent cloned leaves; no optimizer or NN parameter updated by comparison',
                full_optimizer_commit_validation='Actual complete forward/backward and per-module deltas are logged by scientific trainer')
            output.mkdir(parents=True,exist_ok=True)
            (output/'KERNEL_AD_EQUIVALENCE.json').write_text(json.dumps(state,indent=2))
            if not (forward and backward and flags):raise RuntimeError('Actual AOT physics AD comparison failed')
        return evaluated(values)
    model.physics._mathematical_core=lambda:call
    return result


def save(payload,*args,**kwargs):
    if isinstance(payload,dict) and 'state_dict' in payload and 'training_protocol' in payload:
        payload=dict(payload,training_backend_provenance=dict(backend='AOT same-math physical kernel',
            launcher_source_sha256=LAUNCHER_SHA256,
            AOT_adapter_sha256=hashlib.sha256((ADAPTER/'aot_b4_adapter.py').read_bytes()).hexdigest(),
            mathematical_runtime_sha256=hashlib.sha256((RUNTIME/'source-manifest.json').read_bytes()).hexdigest(),
            adapter_states=[dict(snapshot=h.snapshot(),comparison=s) for h,s in handles],
            complete_neural_architecture_unchanged=True))
    return original_save(payload,*args,**kwargs)

integrated_entry.prepare_integrated_model=prepare
torch.save=save
sys.argv=[str(entry),*arguments]
runpy.run_path(str(entry),run_name='__main__')
