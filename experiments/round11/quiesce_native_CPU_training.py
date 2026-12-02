"""Wait for owned CPU training to yield before actual inference profiling."""
from pathlib import Path
import json,time

def quiesce(round_root,timeout=180):
    root=Path(round_root)/'native-CPU-grounding-offload-v1'
    if not root.exists():return dict(CPU_offload_present=False)
    request=root/'FORMAL_GPU_QUIESCENCE_REQUEST.json'
    request.write_text(json.dumps(dict(epoch=time.time(),reason='Exclusive completed-teacher inference/calibration',resume_requires_explicit_resource_release=True),indent=2))
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        active=[]
        for p in Path('/proc').glob('[0-9]*/cmdline'):
            try:args=[x.decode() for x in p.read_bytes().split(b'\0') if x]
            except (OSError,UnicodeDecodeError):continue
            if not any(x.endswith('/train_full_joint.py') for x in args):continue
            if '--device' in args and args[args.index('--device')+1]=='cpu':active.append(int(p.parent.name))
        if not active:return dict(CPU_offload_present=True,actual_CPU_training_processes_exited=True,request=str(request),epoch=time.time())
        time.sleep(2)
    raise TimeoutError('Owned CPU training has not yielded; inference benchmark must wait')
