"""Full-model new-runtime numerical gate, with disclosed old-weight replay."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import torch
torch.set_num_threads(1)
B=Path('/opt/qawm-contact')
M=B/'round11/matched-contact-campaign-v3'
R=B/'round11/integrated-release-v7-margin2'
OUT=B/'round11/full-v7-CPU-check'
OUT.mkdir(exist_ok=False)
sys.path[:0]=[str(M/'source'),str(B/'source-v4-kernel5'),str(R),str(B/'round11/canonical-backend-v5')]
from full_model import FullVisualQAWMContact
from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig
from integrated_entry import prepare_integrated_model
from world_prior_observer import install_world_prior_observer
from joint_data import PublicJointEpisodes
from joint_objective import batch_windows,full_joint_objective
from exact_repair_exit import install as install_repair_exit
fixture=B/'round11/cone-canonicalization-v1'
payload=torch.load(fixture/'frozen-checkpoint.pt',map_location='cpu',weights_only=True)
model=FullVisualQAWMContact(NativeCubeModelConfig(**payload['config']))
model.load_state_dict(payload['state_dict'],strict=True)
prepare_integrated_model(model,backend='tensor',compile_geometry=False,strict=False)
install_world_prior_observer(model)
install_repair_exit(model.physics,enable_training=True)
ready=json.loads((M/'READY.json').read_text())['bindings']
data=PublicJointEpisodes(ready['dataset']['path'],ready['dataset']['sha256'],ready['labels']['path'],ready['labels']['sha256'],
    ready['quality']['path'],ready['quality']['sha256'],events=ready['events']['path'],event_sha=ready['events']['sha256'],
    reward_sidecar=ready['rewards']['path'],reward_sha=ready['rewards']['sha256'])
batch=json.loads((fixture/'status.json').read_text())['original_batch']
episodes={str(e['entry']['episode_id']):e for e in data.episodes}
selected=[(episodes[eid],start) for eid,start in zip(batch['episode_id'],batch['frame_or_start'])]
status=dict(phase='forward',pid=os.getpid(),runtime_sha256=hashlib.sha256((R/'source-manifest.json').read_bytes()).hexdigest(),
    checkpoint_H1_updates=payload['resume']['phase_updates']['H1'],actual_optimizer_updates=0,
    scope='Explicit new-runtime numerical replay of old weights/data; not a trained v7 checkpoint or a nominal Task2 result',
    full_architecture=True,parameters=sum(p.numel() for p in model.parameters()),batch=4,H=1,GPU_used=False)
def save():
    p=OUT/'status.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(status,indent=2));q.replace(p)
save();start=time.monotonic()
try:
    model.train()
    loss,motion,stats=full_joint_objective(model,batch_windows(selected,3,1),0,3,1,'cpu')
    status.update(forward_s=time.monotonic()-start,stats=stats)
    if loss is None:
        raise RuntimeError('Full new-runtime objective rejected: '+str(stats.get('rejected')))
    assert bool(torch.isfinite(loss))
    status.update(phase='backward',loss=float(loss.detach()));save()
    loss.backward()
    groups={}
    for name,param in model.named_parameters():
        g=groups.setdefault(name.split('.')[0],dict(tensors=0,nonzero_gradients=0))
        g['tensors']+=1
        if param.grad is not None:
            assert bool(torch.isfinite(param.grad).all()),name
            g['nonzero_gradients']+=int(bool((param.grad!=0).any()))
    status.update(phase='complete',wall_s=time.monotonic()-start,gradient_groups=groups,
                  original_world_counter_preserved=int(model.world_optimizer_steps)==status['checkpoint_H1_updates'])
    save()
except BaseException as error:
    status.update(phase='failed',error=repr(error),wall_s=time.monotonic()-start);save();raise
