"""Evaluate Kinova action chunks on recorded validation observations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from dataloader.dataset import collate_fn, create_dataset
from train import build_model


def validation_anchors(dataset):
    """Sample motion across each episode and probe the final closing command."""
    probes = {}
    for i in range(len(dataset.episode_metadata)):
        _, actions, first, count = dataset.episode_windows(i)
        if not count:
            continue
        for offset in np.linspace(0, count - 1, num=min(count, 24), dtype=int):
            probes[first + int(offset)] = 'motion'
        closing = np.flatnonzero(np.diff(actions[:, 7]) > 0) + 1
        if closing.size:
            close = int(closing[-1])
            if close < count:
                probes[first + close] = 'close'
            for delay in (15, 10, 6, 3):
                anchor = close - delay
                if 0 <= anchor < count and np.all(actions[anchor:anchor + 3, 7] == 0):
                    probes[first + anchor] = 'approach'
    return sorted(probes.items())


def absolute_targets(actions, anchor_state):
    """Decode joint offsets relative to the same observation for every step."""
    absolute = actions.clone()
    absolute[..., :7] += anchor_state[:, :1, :7]
    return absolute


@torch.inference_mode()
def predict_actions(wrapper, pixels, state, steps, generator):
    """Return absolute joint targets in radians and continuous close scores."""
    state = state.to(wrapper.device, dtype=torch.float32)
    state_norm = wrapper.normalize_state(state).to(wrapper.dtype)
    action_model = wrapper.action_model
    shape = (state.shape[0], action_model.action_len, action_model.output_proj.out_features)
    actions = torch.randn(shape, device=wrapper.device, generator=generator)
    times = torch.linspace(0, 1, steps + 1, device=wrapper.device)
    use_bf16 = wrapper.device.type == 'cuda' and wrapper.dtype == torch.bfloat16
    with torch.amp.autocast('cuda', dtype=wrapper.dtype, enabled=use_bf16):
        features = wrapper.get_vision_features(pixels)
        tokens = action_model.encode_observation(features)
        for start, end in zip(times[:-1], times[1:]):
            output = action_model(t=start.expand(shape[0]), noisy_actions=actions,
                                  qpos_history=state_norm, observation_tokens=tokens)
            actions = actions + output['final_pred'].float() * (end - start)
    actions = absolute_targets(wrapper.denormalize_action(actions), state)
    if not torch.isfinite(actions).all():
        raise ValueError('Kinova policy predicted non-finite actions')
    return actions.cpu()


def evaluate(wrapper, dataset, batch_size, steps, seed):
    probes = validation_anchors(dataset)
    if not probes:
        raise ValueError('No eligible Kinova validation windows')
    generator = torch.Generator(device=wrapper.device).manual_seed(seed)
    joint_error = []
    close_total = close_hits = early_total = early_hits = 0
    for start in range(0, len(probes), batch_size):
        group = probes[start:start + batch_size]
        batch = collate_fn([dataset[index] for index, _ in group])
        predicted = predict_actions(wrapper, batch['pixel_values'], batch['state'], steps, generator)
        expected = absolute_targets(batch['action_sequence'], batch['state'])
        joint_error.extend(torch.rad2deg((predicted[..., :7] - expected[..., :7]).abs()).mean(dim=(1, 2)).tolist())
        closed_within_three = (predicted[:, :3, 7] >= 0.5).any(dim=1).tolist()
        for (_, phase), closed in zip(group, closed_within_three):
            if phase == 'close':
                close_total += 1
                close_hits += closed
            elif phase == 'approach':
                early_total += 1
                early_hits += closed
    return {
        'validation_episodes': len(dataset.episode_ids),
        'probed_windows': len(probes),
        'joint_mae_deg': float(np.mean(joint_error)),
        'close_within_3': {'hits': close_hits, 'total': close_total},
        'early_close_within_3': {'hits': early_hits, 'total': early_total},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--config', type=Path, help='Defaults to config.yaml beside the checkpoint')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--denoise-steps', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or args.denoise_steps < 1:
        parser.error('Batch size and denoise steps must be positive')
    config = OmegaConf.load(args.config or args.checkpoint.with_name('config.yaml'))
    if config.dataset.type != 'kinova':
        parser.error('Expected a Kinova training config')
    dataset = create_dataset(config, val=True)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    stats = checkpoint['kinova_norm_stats']
    if set(dataset.episode_ids).intersection(stats['training_episodes']):
        raise ValueError('Validation episodes overlap the checkpoint training split')
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float32
    action_model, wrapper = build_model(config, dataset, device, dtype, None, norm_stats=stats)
    action_model.load_state_dict(checkpoint['model_state_dict'])
    del checkpoint
    wrapper.eval()
    result = evaluate(wrapper, dataset, args.batch_size, args.denoise_steps, args.seed)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
