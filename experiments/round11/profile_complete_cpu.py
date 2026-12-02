"""Measure unchanged complete world-model dynamics on CPU, without Isaac/GPU use."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument('--output', required=True)
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import torch
torch.set_num_threads(1)
base = Path('/opt/qawm-contact')
sys.path[:0] = [str(base / 'round8/full-joint-neural-release-v10-world-prior'),
               str(base / 'source-v4-kernel5'), str(base / 'round5/integrated-release-v6')]
from full_model import restore_full_model
from Mini.contact_physics_v1.native_model.contracts import PublicObservation

out = Path(args.output)
out.mkdir(parents=True, exist_ok=False)
def save(value):
    temporary = out / 'status.tmp'
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(out / 'status.json')

payload = torch.load(base / 'round9/contact-adaptation-full-model-v2/M0-seed0-fixedH10/checkpoint.pt',
                     map_location='cpu', weights_only=True)
model = restore_full_model(payload, runtime_path=str(base / 'round5/integrated-release-v6'),
                           runtime_sha256='71e25cbb823d8b196dde180a526fb6015bc2881209ab0873716eaee79594fb38',
                           device='cpu', backend='tensor').eval()
model.training_abort_on_invalid_chain = False
observation = PublicObservation.from_dict(torch.load(base / 'round10/public-observation-000.pt',
                                                     map_location='cpu', weights_only=True), model.cfg.image_size)
records = []
torch.manual_seed(2026110101)
with torch.no_grad():
    start = time.perf_counter()
    belief = model.observe(observation, initial_velocity_is_known_zero=True)
    observe_s = time.perf_counter() - start
    for candidates, horizon in ((1, 1),):
        actions = (torch.randn(candidates, horizon, 5) * .35).clamp(-1, 1)
        save(dict(phase='running', candidates=candidates, horizon=horizon,
                  observe_s=observe_s, completed=records, pid=os.getpid()))
        start = time.perf_counter()
        import cProfile, pstats
        profiler = cProfile.Profile()
        profiler.enable()
        prediction = model.imagine(belief.repeat_interleave(candidates), actions)
        profiler.disable()
        with (out / 'profile.txt').open('w') as stream:
            pstats.Stats(profiler, stream=stream).sort_stats('cumtime').print_stats(35)
        seconds = time.perf_counter() - start
        record = dict(candidates=candidates, horizon=horizon, seconds=seconds,
                      valid_candidates=int(prediction.step_validity.all(1).sum()),
                      finite=bool(torch.isfinite(prediction.object_position_m).all()))
        records.append(record)
        print(json.dumps(record), flush=True)
save(dict(phase='complete', observe_s=observe_s, records=records,
          architecture=payload['architecture'], parameters=sum(p.numel() for p in model.parameters()),
          original_physics_constraints=True, cpu_threads=1,
          scope='offline public development observation; throughput experiment, not deployment latency'))
