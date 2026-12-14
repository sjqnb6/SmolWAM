"""Evaluate a manipulation policy checkpoint on the standard LIBERO suites."""

import argparse
import importlib.util
import json
import os
import random
import re
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from models.language_conditioning import InstructionEncoder, language_settings
from utils.libero_images import preprocess_images


SUITES = {'spatial': 'libero_spatial', 'object': 'libero_object', 'goal': 'libero_goal', 'long': 'libero_10'}
CAMERAS = {'observation.images.image': 'agentview_image',
           'observation.images.wrist_image': 'robot0_eye_in_hand_image'}
LANGUAGE_MODES = ('correct', 'disabled', 'shuffled')


def validate_settings(config):
    settings = config.evaluation
    language = language_settings(config)
    mode = settings.get('language_mode', 'correct')
    if mode not in LANGUAGE_MODES or (mode != 'correct' and language is None):
        raise ValueError('Set a valid evaluation.language_mode for the language-conditioned model')
    episodes = settings.episodes_per_suite
    if set(episodes) - SUITES.keys() or not episodes or not any(episodes.values()):
        raise ValueError(f"Set an episode budget for at least one of {', '.join(SUITES)}")
    if any(type(count) is not int or count < 0 for count in episodes.values()):
        raise ValueError("evaluation.episodes_per_suite counts must be non-negative integers")
    for suite, ids in settings.get('task_ids', {}).items():
        if not episodes.get(suite):
            raise ValueError(f"Task selection requires a positive episode budget for {suite}")
        if not ids or any(type(i) is not int or not 0 <= i < 10 for i in ids) or len(ids) != len(set(ids)):
            raise ValueError(f"Set unique task IDs from 0 to 9 for {suite}")
    positive_fields = ('every_n_epochs', 'cpu_threads', 'render_size', 'execution_horizon')
    if config.model.get('architecture') != 'reference_feedback':
        positive_fields += ('denoise_steps',)
    for field in positive_fields:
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


def policy_images(observation, cameras, image_size):
    # The recorded LIBERO images are rotated by 180 degrees relative to the simulator.
    rgb = np.stack([observation[key][::-1, ::-1] for key in cameras])
    return preprocess_images(torch.from_numpy(rgb).permute(0, 3, 1, 2), image_size)


def policy_state(observation, quat2axisangle):
    return np.concatenate((observation['robot0_eef_pos'],
                           quat2axisangle(observation['robot0_eef_quat'].copy()),
                           observation['robot0_gripper_qpos']))


class LiberoPolicy:
    def __init__(self, config, checkpoint):
        from models.model_runner import ModelFactory, VLAWrapper

        self.device = torch.device(config.evaluation.device)
        if self.device.type == 'cuda':
            torch.cuda.set_device(self.device.index or 0)
        self.dtype = (torch.bfloat16 if self.device.type == 'cuda' and torch.cuda.is_bf16_supported()
                      else torch.float32)
        self.image_size = tuple(config.dataset.image_size)
        self.cameras = [CAMERAS[name] for name in config.dataset.camera_names]
        self.action_shape = (1, config.common.action_chunk_size, config.common.action_dim)
        self.steps = config.evaluation.denoise_steps
        language = language_settings(config)
        self.instruction_encoder = None
        self.instruction_cache = {}
        if language is not None and config.evaluation.get('language_mode', 'correct') != 'disabled':
            self.instruction_encoder = InstructionEncoder(language)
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

    def condition_for_task(self, task_language, instruction):
        task_cond = None if self.task_conditions is None else self.task_conditions[task_key(task_language)]
        if self.instruction_encoder is None:
            return task_cond, None, None
        if instruction not in self.instruction_cache:
            features, mask = self.instruction_encoder.encode([instruction])
            self.instruction_cache[instruction] = features.to(self.device, self.dtype), mask.to(self.device)
        return task_cond, *self.instruction_cache[instruction]

    @torch.inference_mode()
    def predict(self, observation, condition, quat2axisangle):
        pixels = policy_images(observation, self.cameras, self.image_size)
        features = self.wrapper.get_vision_features(pixels.unsqueeze(0))
        task_cond, language_tokens, language_mask = condition
        action_model = self.wrapper.action_model
        observation_tokens = action_model.encode_observation(features, task_cond, language_tokens, language_mask)
        state = policy_state(observation, quat2axisangle)
        state = torch.as_tensor(state, device=self.device, dtype=self.dtype).reshape(1, 1, -1)
        state = self.wrapper.normalize_state(state)

        actions = torch.randn(self.action_shape, device=self.device, dtype=self.dtype)
        times = torch.linspace(0, 1, self.steps + 1, device=self.device, dtype=self.dtype)
        for i in range(self.steps):
            output = action_model(
                t=times[i:i+1], noisy_actions=actions, qpos_history=state,
                observation_tokens=observation_tokens)
            actions = actions + output['final_pred'] * (times[i+1] - times[i])
        actions = self.wrapper.denormalize_action(actions)[0].float().cpu().numpy()
        # Dataset: 0 = closed, 1 = open. LIBERO: +1 = closed, -1 = open.
        actions[:, -1] = 1 - 2 * actions[:, -1]
        if not np.isfinite(actions).all():
            raise ValueError("LIBERO policy predicted non-finite controls")
        return np.clip(actions, -1, 1)


class ReferenceFeedbackLiberoPolicy:
    def __init__(self, config, checkpoint):
        from models.reference_feedback import ReferenceFeedbackPolicy

        self.device = torch.device(config.evaluation.device)
        self.cameras = [CAMERAS[name] for name in config.dataset.camera_names]
        self.image_size = tuple(config.dataset.image_size)
        self.use_feedback = config.evaluation.get('use_state_feedback', True)
        task_names = list(config.dataset.task_names)
        if checkpoint.get('task_names', task_names) != task_names:
            raise ValueError('Checkpoint task names differ from the evaluation config')
        self.task_conditions = {
            task_key(name): torch.tensor([index], device=self.device) for index, name in enumerate(task_names)
        }
        self.model = ReferenceFeedbackPolicy(config).to(self.device).eval()
        self.model.load_state_dict(checkpoint['model_state_dict'])

    def condition_for_task(self, task_language, instruction):
        return self.task_conditions[task_key(task_language)]

    @torch.inference_mode()
    def predict(self, observation, task_id, quat2axisangle):
        images = policy_images(observation, self.cameras, self.image_size).unsqueeze(0).to(self.device)
        state = torch.as_tensor(policy_state(observation, quat2axisangle), dtype=torch.float32, device=self.device)
        return self.model.plan(images, state.unsqueeze(0), task_id)

    @torch.inference_mode()
    def action_from_plan(self, plan, step, observation, quat2axisangle):
        state = torch.as_tensor(policy_state(observation, quat2axisangle), dtype=torch.float32, device=self.device)
        motion = self.model.motion(plan, state.reshape(1, 1, -1), slice(step, step + 1),
                                   use_feedback=self.use_feedback)[0, 0]
        # Dataset logits encode open. The simulator uses -1 for open and +1 for close.
        gripper = 1 - 2 * (plan.gripper_logits[:, step] > 0).to(motion.dtype)
        action = torch.cat((motion, gripper)).cpu().numpy()
        if not np.isfinite(action).all():
            raise ValueError('Reference feedback policy predicted non-finite controls')
        return np.clip(action, -1, 1)


def run_episode(env, initial_state, predict, max_steps, execution_horizon, action_from_plan=None, on_step=None):
    env.reset()
    obs = env.set_init_state(initial_state)
    for _ in range(5):
        obs, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        if done:
            if on_step is not None:
                on_step(obs, 0)
            return bool(env.check_success()), 0
    elapsed = 0
    if on_step is not None:
        on_step(obs, elapsed)
    while elapsed < max_steps:
        plan = predict(obs)
        horizon = min(execution_horizon, max_steps - elapsed)
        if action_from_plan is None:
            horizon = min(horizon, len(plan))
        for step in range(horizon):
            action = plan[step] if action_from_plan is None else action_from_plan(plan, step, obs)
            obs, _, done, _ = env.step(action)
            elapsed += 1
            if on_step is not None:
                on_step(obs, elapsed)
            if done:
                return bool(env.check_success()), elapsed
    return False, elapsed


def summarize(trials):
    episodes = sum(result['episodes'] for result in trials)
    successes = sum(result['successes'] for result in trials)
    steps = sum(result['steps'] for result in trials)
    return {'episodes': episodes, 'successes': successes, 'success_rate': successes / episodes,
            'steps': steps, 'mean_steps': steps / episodes}


def evaluate(config, checkpoint_path, output_path, local_rollouts=None):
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
    use_reference_feedback = config.model.get('architecture') == 'reference_feedback'
    policy_class = ReferenceFeedbackLiberoPolicy if use_reference_feedback else LiberoPolicy
    policy = policy_class(config, checkpoint)
    language_mode = settings.get('language_mode', 'correct') if language_settings(config) is not None else None
    action_from_plan = None
    if use_reference_feedback:
        def action_from_plan(plan, step, observation):
            return policy.action_from_plan(plan, step, observation, quat2axisangle)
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
        task_ids = sorted(settings.get('task_ids', {}).get(suite, range(n_tasks)))
        per_task, remainder = divmod(count, len(task_ids))
        extra = set(rng.permutation(task_ids)[:remainder])
        results = []
        for task_id in task_ids:
            episodes = per_task + int(task_id in extra)
            if not episodes:
                continue
            task = task_suite.get_task(task_id)
            instruction = task.language
            if language_mode == 'shuffled':
                instruction = task_suite.get_task((task_id + 1) % n_tasks).language
                if task_key(instruction) == task_key(task.language):
                    raise ValueError('Shuffled instruction matches the original task instruction')
            condition = policy.condition_for_task(task.language, instruction)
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
            rollouts = []
            try:
                for episode, index in enumerate(indices, start=1):
                    seed = (settings.seed + trial) % 2**32
                    env.seed(seed)
                    torch.manual_seed(seed)
                    trial += 1
                    max_steps = settings.max_steps[suite]
                    recording = (local_rollouts.episode(suite, task_id, episode, episodes, max_steps)
                                 if local_rollouts is not None else nullcontext((None, None)))
                    with recording as (on_step, finish):
                        success, duration = run_episode(
                            env, states[int(index)], lambda obs: policy.predict(obs, condition, quat2axisangle),
                            max_steps, settings.execution_horizon, action_from_plan, on_step=on_step)
                        if finish is not None:
                            finish(success)
                    successes += int(success)
                    steps += duration
                    rollouts.append({'initial_state_index': int(index), 'seed': seed,
                                     'success': success, 'steps': duration})
            finally:
                env.close()
            results.append({'task_id': task_id, 'task': task.language, 'episodes': episodes,
                            'instruction': instruction if language_mode in ('correct', 'shuffled') else None,
                            'successes': successes, 'steps': steps, 'success_rate': successes / episodes,
                            'rollouts': rollouts})
            print(f"{suite} task {task_id}: {successes}/{episodes}", flush=True)
        suites[suite] = {**summarize(results), 'tasks': results}

    result = {'epoch': epoch, 'global_step': global_step, 'seconds': time.monotonic() - started,
              'language_mode': language_mode,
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
    parser.add_argument('--local-videos-per-outcome', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.local_videos_per_outcome is not None and args.local_videos_per_outcome < 0:
        parser.error('Video count must be non-negative')
    config = OmegaConf.load(args.config)
    validate_settings(config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    local_rollouts = None
    if args.local_videos_per_outcome is not None:
        from utils.local_libero_rollouts import LocalRollouts

        local_rollouts = LocalRollouts(args.output.parent, args.local_videos_per_outcome)
    try:
        evaluate(config, args.checkpoint, args.output, local_rollouts=local_rollouts)
    except Exception:
        if local_rollouts is not None:
            traceback.print_exc(file=sys.stdout)
        raise


if __name__ == '__main__':
    main()
