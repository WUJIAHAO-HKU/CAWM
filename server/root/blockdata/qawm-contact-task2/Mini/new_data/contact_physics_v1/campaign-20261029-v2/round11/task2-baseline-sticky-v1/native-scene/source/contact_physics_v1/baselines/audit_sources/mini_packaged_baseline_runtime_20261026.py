"""Native package adapters. Importing this module does not import a GPU framework.

Each worker uses one package and one native microbatch at a time. Original model,
data adapter, checkpoint and older completed evaluation sources stay unchanged.
"""
from pathlib import Path
import collections
import copy
import hashlib
import importlib.util
import json
import math
import os
import sys
import time

ROOT = Path('/opt/data/private/qawm_assembly')
PACKAGE = ROOT / 'baseline/checkpoint-packages/completed-baselines-20261025'
OLD_SMOL = ROOT / 'baseline/evaluation/completed-packages-20261025-201541'
TASK = 'Insert the peg into the socket.'
INDICES = tuple(range(7)) + tuple(range(14, 21))
FALLBACK_SITE = '/opt/data/private/openpi/.venv/lib/python3.11/site-packages'


def read(path):
    return json.loads(Path(path).read_text())


def append_dependencies():
    if FALLBACK_SITE not in sys.path:
        sys.path.append(FALLBACK_SITE)


def fingerprint_torch(policy, extra):
    h = hashlib.sha256(json.dumps(extra, sort_keys=True).encode())
    for key, value in policy.state_dict().items():
        x = value.detach().cpu().contiguous()
        h.update(key.encode())
        h.update(str((str(x.dtype), tuple(x.shape))).encode())
        h.update(x.reshape(-1).view(policy_parameter_torch().uint8).numpy().tobytes())
    return h.hexdigest()


def policy_parameter_torch():
    import torch
    return torch


class Metrics:
    def reset_records(self):
        self.records = []
        self.cohort_records = []

    def request(self, command):
        if command != 'metrics':
            raise ValueError('Only saved observational metrics may be requested')
        from qawm_assembly.mini_eval_metrics import statistics
        s = self.records
        return dict(
            format='mini-native-package-metrics-20261026', complete=len(s) == self.n * 100,
            checkpoint=self.descriptor, parameters=self.inventory, contract=self.contract,
            batch_size=self.n, native_microbatch=1, samples=s,
            cohort_policy_call_ms=self.cohort_records,
            inference_ms=statistics([x['inference_ms'] for x in s]),
            generation_inference_ms=statistics([x['inference_ms'] for x in s if x['generates_chunk']]),
            queue_reuse_ms=statistics([x['inference_ms'] for x in s if not x['generates_chunk']]),
            inference_scope=self.inference_scope, host_scope=self.host_scope,
            strict_prepared_GPU_full_policy_comparable=self.prepared_gpu_full_policy,
            action_chunk_accounting=dict(
                predicted_horizon=self.horizon, executed_actions_before_prediction=self.execution_length,
                expected_predictions_per_100_actions=math.ceil(100 / self.execution_length),
                temporal_aggregation=self.descriptor['family'] == 'act'),
        )

    def validate(self, payload, instruction, order):
        import numpy as np
        if instruction != TASK or set(payload) != {'rgb', 'state', 'observation_contract'}:
            raise ValueError('Unexpected language or input fields')
        if payload['observation_contract'] != self.contract['observation_contract']:
            raise ValueError('Require the pinned effective noisy-pose contract')
        rgb, state = payload['rgb'], payload['state']
        if rgb.shape != (self.n, 3, 96, 96) or rgb.dtype != np.uint8:
            raise ValueError('Require recorded-convention uint8 NCHW96 wrist RGB')
        if state.shape != (self.n, 42) or state.dtype != np.float32 or not np.isfinite(state).all():
            raise ValueError('Require finite effective noisy42 float32')
        if not np.allclose(np.linalg.norm(state[:, 17:21], axis=1), 1, rtol=0, atol=2e-6):
            raise ValueError('Require a unit estimated socket quaternion wxyz')
        order = list(range(self.n)) if order is None else list(order)
        if sorted(order) != list(range(self.n)):
            raise ValueError('Visit every independent environment exactly once')
        return rgb, state, order

    def close(self):
        pass


def make_smol(root, name, n):
    spec = importlib.util.spec_from_file_location('preserved_smol_v2', OLD_SMOL / 'runtime/native_smol_adapter_v2.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Smol(Metrics, module.LocalSmolPolicy):
        def __init__(self):
            self.execution_length = 1
            module.LocalSmolPolicy.__init__(self, root, name, n)
            self.policy.config.n_action_steps = 1
            self.policy.reset()
            self.horizon = 50
            self.prepared_gpu_full_policy = True
            self.inference_scope = (
                'Prepared GPU RGB/raw14-state/static task tokens through native normalization, '
                'image preprocessing, VLM/expert, unnormalization and clamp to GPU-ready6D; '
                'CUDA synchronized; H2D/D2H/tokenization/physics/bridge/storage excluded')
            self.host_scope = 'Full native host preprocessing/tokenization/H2D, GPU call and D2H'
            self.inventory.update(checkpoint_training_updates=self.descriptor['step'],
                                  full_training_run_updates=20000,
                                  executed_actions_per_prediction=1)
            self.inventory.pop('training_updates', None)
            self.contract.update(executed_actions_per_prediction=1, n_action_steps=1,
                                 chunk_size=50, inference_setting='Generate50, execute first1, reobserve')
            self.reset(list(range(n)))

        def reset(self, seeds):
            module.LocalSmolPolicy.reset(self, seeds)
            for ctx in self.contexts:
                ctx['queues'] = {'action': collections.deque(maxlen=1)}

        def native_reference(self, rgb, state, seed):
            import numpy as np
            torch = self.torch
            self.policy.reset()
            generator = torch.Generator(device='cuda').manual_seed(seed)
            values = []
            with torch.inference_mode():
                for image, row in zip(rgb, state):
                    batch = self.pre({'observation.images.camera1': torch.from_numpy(image.copy()).float()/255.,
                                      'observation.state': torch.from_numpy(row[list(INDICES)].copy()), 'task': TASK})
                    noise = torch.randn((1, 50, 32), device='cuda', generator=generator)
                    values.append(self.post(self.policy.select_action(batch, noise=noise)).clamp(-1, 1).cpu().numpy().reshape(6))
            return np.stack(values)

    return Smol()


class ACT(Metrics):
    def __init__(self, root, name, n):
        append_dependencies()
        import numpy as np
        import torch
        began = time.perf_counter()
        self.torch = torch
        self.descriptor = read(Path(root) / 'protocol.json')['packages'][name]
        act_root = PACKAGE / 'act'
        sys.path[:0] = [str(act_root), str(act_root/'adapters'), str(act_root/'source'), str(act_root/'source/detr')]
        from load_policy import load_policy
        from act_task import TemporalACT
        self.TemporalACT = TemporalACT
        seed = self.descriptor['fitting_seed']
        self.policy, controller, contract = load_policy(seed, self.descriptor['checkpoint_kind'], act_root)
        self.policy.eval().requires_grad_(False)
        self.stats = controller.stats
        self.horizon, self.execution_length, self.n = 100, 1, n
        self.prepared_gpu_full_policy = False
        self.inference_scope = (
            'Full native host policy:14D state normalization, uint8 image conversion, H2D, '
            'ImageNet normalization and ACT prediction, D2H, native older-query-first temporal '
            'aggregation, action unnormalization and clipping; CUDA synchronized; no physics/bridge/storage')
        self.host_scope = self.inference_scope
        outer = self

        class TimedForward:
            def parameters(self):
                return outer.policy.parameters()

            def __call__(self, *args, **kwargs):
                torch.cuda.synchronize()
                t = time.perf_counter()
                result = outer.policy(*args, **kwargs)
                torch.cuda.synchronize()
                outer.last_prepared_model_ms = (time.perf_counter()-t)*1000
                return result

        self.timed_policy = TimedForward()
        total = sum(v.numel() for v in self.policy.parameters())
        self.inventory = dict(logical_total_parameters=total, logical_model_parameters=total,
                              resident_unique_torch_parameters=total,
                              resident_torch_parameter_bytes=sum(v.numel()*v.element_size() for v in self.policy.parameters()),
                              selector_parameters=0, native_chunk=100, executed_actions_per_prediction=1,
                              dtype_elements={str(d): sum(v.numel() for v in self.policy.parameters() if v.dtype == d)
                                              for d in {v.dtype for v in self.policy.parameters()}},
                              checkpoint_training_updates=self.descriptor['checkpoint_training_updates'],
                              full_training_run_updates=1050000,
                              unique_executed_parameters_on_generation=None,
                              executed_parameter_scope='Logical inventory includes the training-only CVAE encoder; executed-weight breakdown unavailable')
        self.contract = dict(method='ACT', checkpoint_sha256=self.descriptor['sha256'],
                             observation_contract=contract, num_envs=n, native_microbatch=1,
                             state_indices=list(INDICES), chunk_size=100, executed_actions_per_prediction=1,
                             normalization='Saved per-seed mean/std; native ImageNet image normalization',
                             temporal_aggregation='Native older-query-first exp(-0.01*query_index), reset per context/episode',
                             outputs='Six Mini normalized velocity/yaw channels; native unnormalize and component clip[-1,1]')
        self.reset(list(range(n)))
        self.load_ms = (time.perf_counter()-began)*1000
        assert np.asarray(self.stats['qpos_mean']).shape == (14,)
        assert np.asarray(self.stats['action_mean']).shape == (6,)

    def reset(self, seeds):
        if len(seeds) != self.n or len(set(seeds)) != self.n:
            raise ValueError('One seed per context')
        self.controllers = [self.TemporalACT(self.timed_policy, self.stats) for _ in seeds]
        self.seeds = list(map(int, seeds))
        self.reset_records()

    def act(self, payload, instruction=TASK, order=None):
        import numpy as np
        rgb, state, order = self.validate(payload, instruction, order)
        out = np.empty((self.n, 6), np.float32)
        cohort_start = time.perf_counter()
        for i in order:
            controller = self.controllers[i]
            decision = controller.t
            if decision >= 100:
                raise ValueError('Reset before101st action')
            self.torch.cuda.synchronize()
            t = time.perf_counter()
            out[i] = controller.act(rgb[i:i+1], state[i:i+1], observation_contract=self.contract['observation_contract'])[0]
            self.torch.cuda.synchronize()
            ms = (time.perf_counter()-t)*1000
            self.records.append(dict(context=i, episode_seed=self.seeds[i], decision=decision,
                                     episode_first=decision == 0, inference_ms=ms, host_pipeline_ms=ms,
                                     prepared_model_ms=self.last_prepared_model_ms, generates_chunk=True,
                                     native_chunk=100, model_batch=1))
        self.cohort_records.append((time.perf_counter()-cohort_start)*1000)
        if not np.isfinite(out).all() or np.max(np.abs(out)) > 1:
            raise ValueError('Native ACT emitted invalid action')
        return out

    def native_reference(self, rgb, state, seed):
        import numpy as np
        reference = self.TemporalACT(self.policy, self.stats)
        return np.concatenate([reference.act(x[None], s[None], observation_contract=self.contract['observation_contract'])
                               for x, s in zip(rgb, state)], axis=0)

    def fingerprint(self):
        return fingerprint_torch(self.policy, self.stats)


class OpenPI(Metrics):
    def __init__(self, root, name, n):
        began = time.perf_counter()
        append_dependencies()
        import numpy as np
        import torch
        self.torch = torch
        self.descriptor = read(Path(root)/'protocol.json')['packages'][name]
        method = self.descriptor['family']
        os.environ['QAWM_BASELINE_ROOT'] = str(PACKAGE/'support/baseline-root')
        os.environ['OPENPI_DATA_HOME'] = str(PACKAGE/'support/openpi-cache')
        sys.path[:0] = [str(PACKAGE/method/'adapters'), str(PACKAGE/method/'metadata'),
                       str(PACKAGE/'support/openpi-source/src'),
                       str(PACKAGE/'support/openpi-source/packages/openpi-client/src')]
        from openpi.training import data_loader
        from openpi.policies.policy_config import create_trained_policy
        from flax import nnx
        import jax
        import mini_data
        self.jax = jax
        self.select_state = mini_data.select_state
        if not any(d.platform == 'gpu' for d in jax.devices()):
            raise RuntimeError('Native JAX GPU backend is unavailable; CPU fallback is not admitted')
        if method == 'pi0':
            from pi0_config import make_pi0_config
            config = make_pi0_config(Path(root)/'unused-inference-config', seed=42, fsdp_devices=1)
        else:
            from lora_config import make_lora_config
            config = make_lora_config(Path(root)/'unused-inference-config', seed=42, fsdp_devices=2)
        self.config = config
        # The original Mini training factory explicitly constructs float32 stats.
        # Validate them against checkpoint assets, then preserve that dtype/order
        # through the official inference factory instead of guessing transforms.
        data_config = config.data.create(config.assets_dirs, config.model)
        self.normalization_stats = data_config.norm_stats
        asset_stats = read(Path(self.descriptor['path'])/'assets/mini/norm_stats.json')
        asset_stats = asset_stats.get('norm_stats', asset_stats)
        for feature, width in [('state', 14), ('actions', 6)]:
            for field in ['mean', 'std', 'q01', 'q99']:
                actual = np.asarray(getattr(self.normalization_stats[feature], field))
                expected = np.asarray(asset_stats[feature][field], np.float32)
                if actual.shape != (width,) or not np.array_equal(actual, expected):
                    raise ValueError('Training/checkpoint normalization mismatch: '+feature+'/'+field)
        self.native = create_trained_policy(config, self.descriptor['path'],
                                            norm_stats=self.normalization_stats,
                                            sample_kwargs={'num_steps': 10}, default_prompt=TASK)
        self.horizon = config.model.action_horizon
        self.execution_length = self.descriptor['execution_length']
        assert self.horizon == self.descriptor['predicted_horizon']
        self.n = n
        self.prepared_gpu_full_policy = False
        self.inference_scope = (
            'Full native host policy: original MiniInputs camera mapping, saved state normalization, '
            'native resize/tokenization/padding, H2D, synchronized JAX flow prediction, D2H, '
            'native output unnormalization,6D slice and clip, or native chunk queue reuse; '
            'physics/bridge/storage excluded')
        self.host_scope = self.inference_scope
        native_sample = self.native._sample_actions
        outer = self

        def sample(*args, **kwargs):
            jax.block_until_ready((args, kwargs))
            torch.cuda.synchronize()
            tick = time.perf_counter()
            result = native_sample(*args, **kwargs)
            jax.block_until_ready(result)
            torch.cuda.synchronize()
            outer.last_prepared_model_ms = (time.perf_counter()-tick)*1000
            return result

        self.native._sample_actions = sample
        self.parameter_state = nnx.state(self.native._model, nnx.Param)
        leaves = jax.tree.leaves(self.parameter_state)
        self.inventory = dict(logical_model_parameters=sum(x.size for x in leaves),
                              logical_total_parameters=sum(x.size for x in leaves),
                              resident_unique_torch_parameters=0, resident_torch_parameter_bytes=0,
                              resident_unique_jax_parameters=sum(x.size for x in leaves),
                              resident_jax_parameter_bytes=sum(x.size*x.dtype.itemsize for x in leaves),
                              dtype_elements={str(d): sum(x.size for x in leaves if x.dtype == d) for d in {x.dtype for x in leaves}},
                              selector_parameters=0, native_chunk=self.horizon,
                              executed_actions_per_prediction=self.execution_length,
                              checkpoint_training_updates=30000, checkpoint_native_index=29999,
                              unique_executed_parameters_on_queue_reuse=0,
                              unique_executed_parameters_on_generation=None,
                              executed_parameter_scope='Native JAX/Flax parameters external to Torch; executed-weight subset unavailable')
        self.contract = dict(method=method, checkpoint_sha256=self.descriptor['sha256'],
                             observation_contract=mini_data.config()['observation_contract'],
                             num_envs=n, native_microbatch=1, state_indices=list(INDICES),
                             chunk_size=self.horizon, executed_actions_per_prediction=self.execution_length,
                             num_flow_steps=10, normalization='quantile' if method == 'pi05' else 'mean/std',
                             camera_mapping='left_wrist_0_rgb observed; base/right zeros masked false',
                             outputs='Six Mini normalized velocity/yaw channels; native unnormalize and component clip[-1,1]',
                             RNG='Independent context key, fold_in(high32) of low32 full episode seed')
        self.reset(list(range(n)))
        self.load_ms = (time.perf_counter()-began)*1000

    def initial_key(self, seed):
        return self.jax.random.fold_in(self.jax.random.key(int(seed) & 0xffffffff), (int(seed) >> 32) & 0xffffffff)

    def reset(self, seeds):
        if len(seeds) != self.n or len(set(seeds)) != self.n:
            raise ValueError('One independent context seed required')
        self.contexts = [dict(rng=self.initial_key(s), queue=collections.deque(), decision=0, seed=int(s)) for s in seeds]
        self.reset_records()

    def predict(self, image, selected, ctx):
        import numpy as np
        self.native._rng = ctx['rng']
        result = self.native.infer(dict(rgb=image, state=selected, prompt=TASK))
        ctx['rng'] = self.native._rng
        actions = np.asarray(result['actions'])[:, :6]
        if actions.shape != (self.horizon, 6) or not np.isfinite(actions).all():
            raise ValueError('Invalid native OpenPI chunk')
        return np.clip(actions, -1, 1).astype(np.float32)

    def act(self, payload, instruction=TASK, order=None):
        import numpy as np
        rgb, state, order = self.validate(payload, instruction, order)
        out = np.empty((self.n, 6), np.float32)
        cohort_start = time.perf_counter()
        for i in order:
            ctx = self.contexts[i]
            if ctx['decision'] >= 100:
                raise ValueError('Reset before101st action')
            self.torch.cuda.synchronize()
            tick = time.perf_counter()
            selected = self.select_state(state[i], observation_contract=self.contract['observation_contract'])
            generation = not ctx['queue']
            if generation:
                ctx['queue'].extend(self.predict(rgb[i], selected, ctx)[:self.execution_length])
            out[i] = ctx['queue'].popleft()
            self.torch.cuda.synchronize()
            elapsed = (time.perf_counter()-tick)*1000
            self.records.append(dict(context=i, episode_seed=ctx['seed'], decision=ctx['decision'],
                                     episode_first=ctx['decision'] == 0, inference_ms=elapsed,
                                     host_pipeline_ms=elapsed, generates_chunk=generation,
                                     prepared_model_ms=self.last_prepared_model_ms if generation else None,
                                     native_chunk=self.horizon, model_batch=1))
            ctx['decision'] += 1
        self.cohort_records.append((time.perf_counter()-cohort_start)*1000)
        return out

    def native_reference(self, rgb, state, seed):
        import numpy as np
        # Independent full native Policy.infer path with the original transform chain.
        queue = collections.deque()
        self.native._rng = self.initial_key(seed)
        result = []
        for image, row in zip(rgb, state):
            if not queue:
                selected = self.select_state(row, observation_contract=self.contract['observation_contract'])
                full = self.native.infer(dict(rgb=image, state=selected, prompt=TASK))
                queue.extend(np.clip(np.asarray(full['actions'])[:, :6], -1, 1).astype(np.float32)[:self.execution_length])
            result.append(queue.popleft())
        return np.stack(result)

    def fingerprint(self):
        import numpy as np
        h = hashlib.sha256()
        for path, value in self.jax.tree_util.tree_flatten_with_path(self.parameter_state)[0]:
            array = np.asarray(value)
            h.update(str((path, array.shape, str(array.dtype))).encode())
            h.update(array.tobytes())
        h.update(json.dumps(self.contract['normalization']).encode())
        stats = Path(self.descriptor['path'])/'assets/mini/norm_stats.json'
        h.update(stats.read_bytes())
        for feature in sorted(self.normalization_stats):
            for field in ['mean', 'std', 'q01', 'q99']:
                value = np.asarray(getattr(self.normalization_stats[feature], field))
                h.update(str((feature, field, str(value.dtype), value.shape)).encode())
                h.update(value.tobytes())
        return h.hexdigest()


def backend(root, name, n):
    append_dependencies()
    import torch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    descriptor = read(Path(root)/'protocol.json')['packages'][name]
    if descriptor['family'] == 'smolvla':
        return make_smol(root, name, n)
    if descriptor['family'] == 'act':
        return ACT(root, name, n)
    if descriptor['family'] == 'dp':
        from diffusion_baseline import DP
        return DP(root, name, n)
    return OpenPI(root, name, n)
