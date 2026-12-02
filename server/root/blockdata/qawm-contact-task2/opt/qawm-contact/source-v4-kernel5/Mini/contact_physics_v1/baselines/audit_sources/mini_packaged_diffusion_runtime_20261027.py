"""Native packaged DP EMA inference, isolated observation history and RNG per robot.

No model/framework is imported until a GPU-admitted worker constructs DP.
"""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

from native_baselines import Metrics, PACKAGE, INDICES, FALLBACK_SITE, read, fingerprint_torch


class DP(Metrics):
    def __init__(self, root, name, n):
        # DP's pinned old scheduler has its own dependency tree. The unrelated
        # modern VLA Transformers/Hub environment must not leak into this worker.
        sys.path[:] = [p for p in sys.path if p != FALLBACK_SITE]
        sys.path.insert(0, str(Path(root)/'runtime/dp-python-site'))
        import torch
        from omegaconf import OmegaConf
        self.torch = torch
        self.descriptor = read(Path(root)/'protocol.json')['packages'][name]
        began = time.perf_counter()
        dp_root = PACKAGE/'dp'
        spec = importlib.util.spec_from_file_location('packaged_native_DP_loader', dp_root/'load_policy.py')
        loader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loader)
        self.policy, controller, contract = loader.load_policy(
            checkpoint=self.descriptor['checkpoint_kind'], device='cuda', dp_root=dp_root)
        self.policy.eval().requires_grad_(False)
        if any(p.dtype != torch.float32 for p in self.policy.parameters()):
            raise ValueError('Packaged DP inference requires its original FP32 tensors')
        self.Controller = type(controller)
        self.n, self.horizon, self.execution_length = n, 16, 8
        self.device = next(self.policy.parameters()).device
        if (self.policy.horizon, self.policy.n_obs_steps, self.policy.n_action_steps,
                self.policy.num_inference_steps) != (16, 2, 8, 100):
            raise ValueError('Packaged native DP horizon/history/scheduler contract changed')
        self.prepared_gpu_full_policy = False
        self.inference_scope = (
            'Complete native host DP controller:previous/current wrist RGB and effective14-state '
            'history,H2D,saved normalization,ResNet18,100-step DDPM UNet,unnormalization,D2H '
            'and native8-action queue/clip; synchronized; excludes physics/bridge/storage')
        self.host_scope = self.inference_scope
        learned = sum(p.numel() for k,p in self.policy.named_parameters() if not k.startswith('normalizer.'))
        resident = sum(p.numel() for p in self.policy.parameters())
        self.inventory = dict(logical_total_parameters=learned, logical_model_parameters=learned,
            resident_unique_torch_parameters=resident,
            resident_torch_parameter_bytes=sum(p.numel()*p.element_size() for p in self.policy.parameters()),
            saved_normalizer_parameter_elements=resident-learned, selector_parameters=0,
            unique_executed_parameters_on_generation=learned, unique_executed_parameters_on_queue_reuse=0,
            executed_parameter_scope='All deployed ResNet18/UNet weights on generation; native queue calls use zero learned weights',
            inference_weights='ema_model', dtype_elements={'torch.float32':resident}, native_chunk=16,
            returned_action_chunk=8, executed_actions_per_prediction=8, observation_steps=2,
            denoising_steps=100, checkpoint_training_updates=self.descriptor['checkpoint_training_updates'],
            full_training_run_updates=189131, planned_training_updates=1000000,
            training_stopped_before_target=True, training_optimizer_loaded_for_inference=False)
        self.contract = dict(method='DP', checkpoint_sha256=self.descriptor['sha256'],
            observation_contract=contract, num_envs=n, native_microbatch=1,
            state_indices=list(INDICES), chunk_size=16, returned_action_chunk=8,
            executed_actions_per_prediction=8, observation_steps=2, denoising_steps=100,
            precision='FP32', inference_weights='ema_model',
            normalization='Original strictly loaded EMA normalizer; no new fit',
            history='Native previous/current observations updated every action; duplicate initial observation',
            context_RNG='Independent saved CPU/CUDA native default-generator states; global states restored after each context',
            outputs='Six native Mini normalized command channels; original finite_action clip[-1,1]',
            effective_training_config=OmegaConf.to_container(OmegaConf.load(dp_root/'config.yaml'), resolve=False))
        outer = self

        class TimedPolicy:
            def parameters(self):
                return outer.policy.parameters()

            def reset(self):
                return outer.policy.reset()

            def predict_action(self, obs):
                outer.sync()
                tick = time.perf_counter()
                result = outer.policy.predict_action(obs)
                outer.sync()
                if result['action'].shape != (1,8,6) or result['action_pred'].shape != (1,16,6):
                    raise ValueError('Native DP output shape changed')
                outer.last_prepared_model_ms = (time.perf_counter()-tick)*1000
                return result

        self.timed_policy = TimedPolicy()
        self.reset(list(range(n)))
        self.load_ms = (time.perf_counter()-began)*1000

    def sync(self):
        if self.device.type == 'cuda':
            self.torch.cuda.synchronize(self.device)

    def new_rng(self, seed):
        result = dict(cpu=self.torch.Generator(device='cpu').manual_seed(seed).get_state())
        if self.device.type == 'cuda':
            result['cuda'] = self.torch.Generator(device=self.device).manual_seed(seed).get_state()
        return result

    @contextmanager
    def context_rng(self, state):
        devices = [self.device.index or 0] if self.device.type == 'cuda' else []
        with self.torch.random.fork_rng(devices=devices):
            self.torch.set_rng_state(state['cpu'])
            if devices:
                self.torch.cuda.set_rng_state(state['cuda'], self.device)
            try:
                yield
            finally:
                state['cpu'] = self.torch.get_rng_state()
                if devices:
                    state['cuda'] = self.torch.cuda.get_rng_state(self.device)

    def reset(self, seeds):
        if len(seeds) != self.n or len(set(seeds)) != self.n:
            raise ValueError('Require a distinct seed per independent DP context')
        self.controllers = [self.Controller(self.timed_policy) for _ in seeds]
        self.rngs = [self.new_rng(int(seed)) for seed in seeds]
        self.seeds = list(map(int,seeds))
        self.decisions = [0]*self.n
        self.reset_records()

    def act(self, payload, instruction='Insert the peg into the socket.', order=None):
        import numpy as np
        rgb, state, order = self.validate(payload, instruction, order)
        out = np.empty((self.n,6), np.float32)
        tick = time.perf_counter()
        for i in order:
            decision = self.decisions[i]
            if decision >= 100:
                raise ValueError('Reset DP before101st action')
            generation = not self.controllers[i].queue
            self.last_prepared_model_ms = None
            self.sync()
            began = time.perf_counter()
            with self.context_rng(self.rngs[i]):
                value = self.controllers[i].act(rgb[i:i+1], state[i:i+1],
                    observation_contract=self.contract['observation_contract'])
            self.sync()
            elapsed = (time.perf_counter()-began)*1000
            if np.asarray(value).shape != (1,6) or not np.isfinite(value).all() or np.max(np.abs(value))>1:
                raise ValueError('Native DP emitted invalid actions')
            out[i] = value[0]
            self.decisions[i] += 1
            self.records.append(dict(context=i, episode_seed=self.seeds[i], decision=decision,
                episode_first=decision==0, inference_ms=elapsed, host_pipeline_ms=elapsed,
                prepared_model_ms=self.last_prepared_model_ms, generates_chunk=generation,
                native_chunk=16, returned_action_chunk=8, model_batch=1))
        self.cohort_records.append((time.perf_counter()-tick)*1000)
        return out

    def native_reference(self, rgb, state, seed):
        import numpy as np
        controller = self.Controller(self.policy)
        rng = self.new_rng(seed)
        output = []
        for image, row in zip(rgb,state):
            with self.context_rng(rng):
                output.append(controller.act(image[None], row[None],
                    observation_contract=self.contract['observation_contract']))
        return np.concatenate(output)

    def fingerprint(self):
        return fingerprint_torch(self.policy, dict(normalization='strict saved EMA', denoising_steps=100))
