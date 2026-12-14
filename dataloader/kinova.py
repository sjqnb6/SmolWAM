"""Read the Kinova demonstrations and weight quiet action windows."""

import json
from pathlib import Path

import numpy as np
import torch

from .libero import LiberoLeRobotDataset


class KinovaLeRobotDataset(LiberoLeRobotDataset):
    def __init__(self, config, *, val=False):
        common = config.common
        if (common.state_dim, common.action_dim, common.proprio_len) != (8, 8, 1):
            raise ValueError('Kinova expects seven joint angles, a gripper command and one state frame')
        if config.model.get('use_task_cond', False) or config.model.get('language') is not None:
            raise ValueError('The Kinova dataset uses a single task with VTT and language conditioning disabled')
        root = Path(config.dataset.dataset_dir).expanduser()
        split_path = Path(config.dataset.get('split_path', root / 'meta/split.json')).expanduser()
        split = json.loads(split_path.read_text(encoding='utf-8'))
        train_ids = [row['dataset_episode_index'] for row in split['train']]
        val_ids = [row['dataset_episode_index'] for row in split['validation']]
        all_ids = train_ids + val_ids
        if not train_ids or not val_ids or len(all_ids) != len(set(all_ids)):
            raise ValueError(f'Expected nonempty, disjoint episode lists in {split_path}')

        self.split = 'validation' if val else 'train'
        super().__init__(config, load_task_conditions=False, episode_ids=val_ids if val else train_ids)
        self.episode_ids = [episode['episode_index'] for episode in self.episode_metadata]
        for i in range(len(self.episode_metadata)):
            states, actions, _, _ = self.episode_windows(i)
            if not np.isin(states[:, 7], [0, 1]).all() or not np.isin(actions[:, 7], [0, 1]).all():
                raise ValueError('Kinova gripper commands must be 0 (open) or 1 (closed)')

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        actions = sample['action_sequence'].clone()
        actions[:, :7] -= sample['state'][0, :7]
        sample['action_sequence'] = actions
        return sample

    def episode_windows(self, index):
        """Return the per-episode arrays, first sample index and valid anchor count."""
        episode = self.episode_metadata[index]
        start, end = episode['dataset_from_index'], episode['dataset_to_index']
        first = int(self.sample_ends[index - 1]) if index else 0
        return self.states[start:end].numpy(), self.actions[start:end].numpy(), first, int(self.sample_ends[index]) - first

    def training_inputs(self, config):
        """Compute train-only relative-action scales and one weight per valid anchor."""
        if self.split != 'train':
            raise ValueError('Compute Kinova normalization and sampler weights from the training split')
        settings = config.dataset.sampling
        weight = settings.stationary_weight
        if not 0 < weight <= 1 or settings.stationary_deg <= 0:
            raise ValueError('Expected a stationary weight in (0, 1] and a positive angle threshold')
        if min(settings.protect_gripper_seconds, settings.protect_tail_seconds, settings.near_close_deg) < 0:
            raise ValueError('Kinova sampling protection thresholds must be non-negative')
        q = config.dataset.action_scale_quantile
        if not 0 < q <= 1:
            raise ValueError('Expected an action scale quantile in (0, 1]')
        state_rows, deltas = [], []
        weights = np.ones(len(self), dtype=np.float64)
        quiet_count = protected_count = 0
        for i in range(len(self.episode_metadata)):
            states, actions, first, count = self.episode_windows(i)
            state_rows.append(states)
            if count == 0:
                continue
            anchors = np.arange(count)
            targets = actions[anchors[:, None] + np.arange(self.action_chunk_size)]
            relative_joints = targets[:, :, :7] - states[anchors, None, :7]
            deltas.append(relative_joints.reshape(-1, 7))

            low = np.minimum(relative_joints.min(axis=1), 0)
            high = np.maximum(relative_joints.max(axis=1), 0)
            arm_quiet = np.max(np.rad2deg(high - low), axis=1) < settings.stationary_deg
            grip_quiet = np.all(targets[:, :, 7] == states[anchors, None, 7], axis=1)
            quiet = arm_quiet & grip_quiet
            protected = protected_anchors(states, actions[:, 7], anchors, self.fps, settings)
            quiet_count += int(quiet.sum())
            protected_count += int((quiet & protected).sum())
            weights[first + anchors[quiet & ~protected]] = weight

        # Symmetric scales keep zero joint displacement at zero in model space.
        scale = np.maximum(np.quantile(np.abs(np.concatenate(deltas)), q, axis=0), 1e-4)
        states = np.concatenate(state_rows)
        stats = {
            'action': {'min': [-x for x in scale.tolist()] + [0.0], 'max': scale.tolist() + [1.0]},
            'state': {'min': states[:, :7].min(axis=0).tolist() + [0.0],
                      'max': states[:, :7].max(axis=0).tolist() + [1.0]},
            'training_episodes': self.episode_ids,
            'arm_action': 'joint_target_relative_to_anchor_rad',
        }
        return stats, torch.from_numpy(weights), quiet_count, protected_count


def protected_anchors(states, commands, anchors, fps, settings):
    """Keep gripper transitions, the approach dwell and the terminal hold."""
    margin = round(fps * settings.protect_gripper_seconds)
    tail = round(fps * settings.protect_tail_seconds)
    protected = anchors >= len(anchors) - tail
    for edge in np.flatnonzero(np.diff(commands)) + 1:
        protected |= (anchors >= edge - margin) & (anchors <= edge + margin)
        if commands[edge] == 1:
            distance = np.abs(np.rad2deg(states[:edge, :7] - states[edge, :7])).max(axis=1)
            outside = np.flatnonzero((commands[:edge] != 0) | (distance > settings.near_close_deg))
            dwell_start = int(outside[-1] + 1) if outside.size else 0
            protected |= (anchors >= dwell_start) & (anchors < edge)
    return protected
