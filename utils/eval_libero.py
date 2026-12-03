"""Evaluate a LiLa-WAM checkpoint on the standard LIBERO suites."""

import argparse
import importlib.util
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from models.model_runner import ModelFactory, VLAWrapper
from utils.libero_images import preprocess_images


SUITES = {'spatial': 'libero_spatial', 'object': 'libero_object', 'goal': 'libero_goal', 'long': 'libero_10'}
CAMERAS = {'observation.images.image': 'agentview_image',
           'observation.images.wrist_image': 'robot0_eye_in_hand_image'}


def validate_settings(config):
    settings = config.evaluation
    episodes = settings.episodes_per_suite
    if set(episodes) - SUITES.keys() or not episodes or not any(episodes.values()):
        raise ValueError(f"Set an episode budget for at least one of {', '.join(SUITES)}")
    if any(type(count) is not int or count < 0 for count in episodes.values()):
        raise ValueError("evaluation.episodes_per_suite counts must be non-negative integers")
    for field in ('every_n_epochs', 'cpu_threads', 'render_size', 'denoise_steps', 'execution_horizon'):
        value = settings[field]
        if type(value) is not int or value < 1:
            raise ValueError(f"evaluation.{field} must be a positive integer")
    if settings.execution_horizon > config.common.action_chunk_size:
        raise ValueError("evaluation.execution_horizon exceeds the model action chunk")
    if any(type(settings.max_steps.get(suite)) is not int or settings.max_steps[suite] < 1
           for suite, count in episodes.items() if count):
        raise ValueError("Set a positive evaluation.max_steps for each selected suite")
    if settings.renderer not in ('osmesa', 'egl'):
        raise ValueError("evaluation.renderer must be osmesa or egl")
    if type(settings.seed) is not int or not 0 <= settings.seed < 2**32:
        raise ValueError("evaluation.seed must be an unsigned 32-bit integer")
    timeout = settings.get('timeout_seconds')
    if timeout is not None and (type(timeout) is not int or timeout < 1):
        raise ValueError("evaluation.timeout_seconds must be null or a positive integer")


def configure_simulator(settings, output_dir):
    os.environ['MUJOCO_GL'] = settings.renderer
    os.environ['PYOPENGL_PLATFORM'] = settings.renderer
    os.environ.setdefault('NUMBA_CACHE_DIR', str((output_dir / 'numba_cache').resolve()))
    if settings.get('cuda_visible_devices') is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(settings.cuda_visible_devices)

    # Use a worker-local config for an official checkout with packaged assets.
    # Existing explicit LIBERO_CONFIG_PATH settings can point to an external asset install.
    if 'LIBERO_CONFIG_PATH' in os.environ:
        path = Path(os.environ['LIBERO_CONFIG_PATH']).expanduser().resolve()
        if not (path / 'config.yaml').is_file():
            raise FileNotFoundError(f"Missing LIBERO simulator configuration: {path / 'config.yaml'}")
        os.environ['LIBERO_CONFIG_PATH'] = str(path)
        return
    spec = importlib.util.find_spec('libero')
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError("Install the official LIBERO simulator in the evaluation Python environment")
    root = Path(next(iter(spec.submodule_search_locations))).resolve() / 'libero'
    paths = {'benchmark_root': root, 'bddl_files': root / 'bddl_files', 'init_states': root / 'init_files',
             'assets': root / 'assets', 'datasets': root.parent / 'datasets'}
    if not paths['assets'].is_dir() and (Path.home() / '.libero/config.yaml').is_file():
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save({name: str(path) for name, path in paths.items()}, output_dir / 'config.yaml')
    os.environ['LIBERO_CONFIG_PATH'] = str(output_dir.resolve())


def task_key(language):
    return re.sub(r'[^a-z0-9]+', ' ', language.lower()).strip()


class LiberoPolicy:
    def __init__(self, config, checkpoint):
        self.device = torch.device(config.evaluation.device)
        if self.device.type == 'cuda':
            torch.cuda.set_device(self.device.index or 0)
        self.dtype = (torch.bfloat16 if self.device.type == 'cuda' and torch.cuda.is_bf16_supported()
                      else torch.float32)
        self.image_size = tuple(config.dataset.image_size)
        self.cameras = [CAMERAS[name] for name in config.dataset.camera_names]
        self.action_shape = (1, config.common.action_chunk_size, config.common.action_dim)
        self.steps = config.evaluation.denoise_steps
        vision_cfg = config.model.vision_encoder
        encoder, hidden_size, registers, patch_size = ModelFactory.create_vision_encoder(
            vision_cfg.checkpoint_path, self.dtype, self.device)
        use_task_cond = config.model.use_task_cond
        action_model = ModelFactory.create_action_model(
            config, hidden_size, len(vision_cfg.feat_layers),
            task_cond_dim=hidden_size if use_task_cond else None, patch_size=patch_size)
        action_model.load_state_dict(checkpoint['model_state_dict'])
        action_model.to(self.device, self.dtype)
        stats_path = Path(config.dataset.norm_stats_path).expanduser()
        self.wrapper = VLAWrapper(
            vision_encoder=encoder, action_model=action_model, time_sampler=config.training.time_sampler,
            feat_layers=vision_cfg.feat_layers, include_cls_register=vision_cfg.include_cls_register,
            num_register_tokens=registers, device=self.device, dtype=self.dtype,
            norm_stats_path=stats_path, norm_stats_key='libero').eval()
        self.task_conditions = None
        if use_task_cond:
            with stats_path.open() as f:
                prepared = json.load(f)['libero']
            self.task_conditions = {
                task_key(name): torch.tensor(prepared['task_conditions'][task_id],
                                            device=self.device, dtype=self.dtype).unsqueeze(0)
                for task_id, name in prepared['task_names'].items()
            }

    @torch.inference_mode()
    def predict(self, observation, task_cond, quat2axisangle):
        # FastWAM's LIBERO data uses both simulator images rotated by 180 degrees.
        rgb = np.stack([observation[key][::-1, ::-1] for key in self.cameras])
        pixels = preprocess_images(torch.from_numpy(rgb).permute(0, 3, 1, 2), self.image_size)
        features = self.wrapper.get_vision_features(pixels.unsqueeze(0))
        state = np.concatenate((observation['robot0_eef_pos'],
                                quat2axisangle(observation['robot0_eef_quat'].copy()),
                                observation['robot0_gripper_qpos']))
        state = torch.as_tensor(state, device=self.device, dtype=self.dtype).reshape(1, 1, -1)
        state = self.wrapper.normalize_state(state)

        actions = torch.randn(self.action_shape, device=self.device, dtype=self.dtype)
        times = torch.linspace(0, 1, self.steps + 1, device=self.device, dtype=self.dtype)
        for i in range(self.steps):
            output = self.wrapper.action_model(
                t=times[i:i+1], noisy_actions=actions, qpos_history=state,
                dino_features_list=features, task_cond=task_cond)
            actions = actions + output['final_pred'] * (times[i+1] - times[i])
        actions = self.wrapper.denormalize_action(actions)[0].float().cpu().numpy()
        # Dataset: 0 = closed, 1 = open. LIBERO: +1 = closed, -1 = open.
        actions[:, -1] = 1 - 2 * actions[:, -1]
        if not np.isfinite(actions).all():
            raise ValueError("LIBERO policy predicted non-finite controls")
        return np.clip(actions, -1, 1)


def run_episode(env, initial_state, predict, max_steps, execution_horizon):
    env.reset()
    obs = env.set_init_state(initial_state)
    for _ in range(5):
        obs, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        if done:
            return bool(env.check_success()), 0
    elapsed = 0
    while elapsed < max_steps:
        chunk = predict(obs)[:min(execution_horizon, max_steps - elapsed)]
        for action in chunk:
            obs, _, done, _ = env.step(action)
            elapsed += 1
            if done:
                return bool(env.check_success()), elapsed
    return False, elapsed


def summarize(trials):
    episodes = sum(result['episodes'] for result in trials)
    successes = sum(result['successes'] for result in trials)
    steps = sum(result['steps'] for result in trials)
    return {'episodes': episodes, 'successes': successes, 'success_rate': successes / episodes,
            'steps': steps, 'mean_steps': steps / episodes}


def evaluate(config, checkpoint_path, output_path):
    started = time.monotonic()
    settings = config.evaluation
    configure_simulator(settings, output_path.parent / 'simulator')
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle

    torch.set_num_threads(settings.cpu_threads)
    torch.manual_seed(settings.seed)
    np.random.seed(settings.seed)
    random.seed(settings.seed)
    rng = np.random.default_rng(settings.seed)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    epoch, global_step = checkpoint['epoch'], checkpoint['global_step']
    policy = LiberoPolicy(config, checkpoint)
    del checkpoint

    suites = {}
    trial = 0
    for suite, count in settings.episodes_per_suite.items():
        if count == 0:
            continue
        task_suite = benchmark.get_benchmark_dict()[SUITES[suite]]()
        n_tasks = task_suite.get_num_tasks()
        if n_tasks != 10:
            raise ValueError(f"{suite} has {n_tasks} tasks. Install the original LIBERO benchmark for its 10-task suite.")
        per_task, remainder = divmod(count, n_tasks)
        extra = set(rng.permutation(n_tasks)[:remainder])
        results = []
        for task_id in range(n_tasks):
            episodes = per_task + int(task_id in extra)
            if not episodes:
                continue
            task = task_suite.get_task(task_id)
            task_cond = None if policy.task_conditions is None else policy.task_conditions[task_key(task.language)]
            problem_dir = Path(get_libero_path('bddl_files')) / task.problem_folder
            init_file = Path(get_libero_path('init_states')) / task.problem_folder / task.init_states_file
            # The installed benchmark's trusted initial states may contain NumPy objects.
            states = torch.load(init_file, map_location='cpu', weights_only=False)
            if not len(states):
                raise ValueError(f"No initial states in {init_file}")
            indices = np.resize(rng.permutation(len(states)), episodes)
            env = OffScreenRenderEnv(bddl_file_name=str(problem_dir / task.bddl_file),
                                     camera_heights=settings.render_size, camera_widths=settings.render_size)
            successes = steps = 0
            try:
                for index in indices:
                    seed = (settings.seed + trial) % 2**32
                    env.seed(seed)
                    torch.manual_seed(seed)
                    trial += 1
                    success, duration = run_episode(
                        env, states[int(index)], lambda obs: policy.predict(obs, task_cond, quat2axisangle),
                        settings.max_steps[suite], settings.execution_horizon)
                    successes += int(success)
                    steps += duration
            finally:
                env.close()
            results.append({'task_id': task_id, 'task': task.language, 'episodes': episodes,
                            'successes': successes, 'steps': steps, 'success_rate': successes / episodes})
            print(f"{suite} task {task_id}: {successes}/{episodes}", flush=True)
        suites[suite] = {**summarize(results), 'tasks': results}

    result = {'epoch': epoch, 'global_step': global_step, 'seconds': time.monotonic() - started,
              'suites': suites, 'overall': summarize(list(suites.values())),
              'macro_success_rate': sum(s['success_rate'] for s in suites.values()) / len(suites)}
    temporary = output_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2), encoding='utf-8')
    temporary.replace(output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    config = OmegaConf.load(args.config)
    validate_settings(config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    evaluate(config, args.checkpoint, args.output)


if __name__ == '__main__':
    main()
