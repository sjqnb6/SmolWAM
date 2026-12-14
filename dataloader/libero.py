"""Read local LIBERO demonstrations in the LeRobot v3 layout."""

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset
from torchcodec.decoders import VideoDecoder

from models.language_conditioning import InstructionEncoder, language_settings
from utils.libero_images import preprocess_images


class LiberoLeRobotDataset(Dataset):
    def __init__(self, config, *, load_task_conditions=True, episode_ids=None):
        self.root = Path(config.dataset.dataset_dir).expanduser()
        self.camera_names = list(config.dataset.camera_names)
        if len(self.camera_names) != 2 or len(set(self.camera_names)) != 2:
            raise ValueError("LIBERO requires two distinct camera names")

        self.image_size = tuple(config.dataset.image_size)  # (W, H)
        self.action_chunk_size = config.common.action_chunk_size
        self.reference_feedback = config.model.get('architecture') == 'reference_feedback'
        self.use_future_feat = config.model.get('future_feat', {}).get('enabled', False)
        self.future_offset = config.dataset.get('future_frame_offset')
        if self.future_offset is None:
            self.future_offset = self.action_chunk_size
        stats_path = config.dataset.get('norm_stats_path')
        self.stats_path = Path(stats_path).expanduser() if stats_path and not self.reference_feedback else None
        self.decoders = OrderedDict()

        with (self.root / 'meta/info.json').open() as f:
            info = json.load(f)
        if info.get('codebase_version') != 'v3.0':
            raise ValueError(f"Expected LeRobot v3.0 at {self.root}")
        self.fps = info['fps']
        self.video_path = info['video_path']

        columns = ['episode_index', 'dataset_from_index', 'dataset_to_index']
        for camera in self.camera_names:
            columns.extend(f'videos/{camera}/{key}' for key in
                           ('chunk_index', 'file_index', 'from_timestamp'))
        episodes = pq.read_table(self.root / 'meta/episodes', columns=columns)
        self.episode_metadata = episodes.sort_by('dataset_from_index').to_pylist()
        if not self.episode_metadata:
            raise ValueError(f"No episodes found at {self.root}")

        table = pq.read_table(
            self.root / 'data',
            columns=['index', 'episode_index', 'task_index', 'action', 'observation.state'],
        ).sort_by('index')
        starts = np.array([ep['dataset_from_index'] for ep in self.episode_metadata])
        ends = np.array([ep['dataset_to_index'] for ep in self.episode_metadata])
        lengths = ends - starts
        indices = table['index'].to_numpy()
        if (not np.array_equal(starts, np.r_[0, ends[:-1]]) or ends[-1] != len(table)
                or np.any(lengths <= 0) or not np.array_equal(indices, np.arange(len(table)))):
            raise ValueError("LeRobot episode ranges must cover the data without gaps or overlap")
        all_episode_ids = [episode['episode_index'] for episode in self.episode_metadata]
        if not np.array_equal(table['episode_index'].to_numpy(), np.repeat(all_episode_ids, lengths)):
            raise ValueError("LeRobot data rows do not match their episode ranges")

        task_ids = table['task_index'].to_numpy()
        self.episode_tasks = task_ids[starts]
        if not np.array_equal(task_ids, np.repeat(self.episode_tasks, lengths)):
            raise ValueError("Expected one LIBERO task per demonstration")
        if episode_ids is not None:
            selected = np.isin(all_episode_ids, list(episode_ids))
            if not selected.any() or set(episode_ids) - set(all_episode_ids):
                raise ValueError(f"Invalid episode selection at {self.root}")
            self.episode_metadata = [episode for episode, keep in zip(self.episode_metadata, selected) if keep]
            self.episode_tasks = self.episode_tasks[selected]
            lengths = lengths[selected]
        tasks = pq.read_table(self.root / 'meta/tasks.parquet', columns=['task_index', 'task'])
        task_names = dict(zip(tasks['task_index'].to_pylist(), tasks['task'].to_pylist()))
        self.task_names = {int(task): task_names[task] for task in sorted(set(self.episode_tasks))}
        self.task_indices = {task: index for index, task in enumerate(self.task_names)}

        self.actions = self._read_vectors(table['action'], config.common.action_dim)
        self.states = self._read_vectors(table['observation.state'], config.common.state_dim)
        last_offset = self.action_chunk_size if self.reference_feedback else self.action_chunk_size - 1
        if self.use_future_feat:
            last_offset = max(last_offset, self.future_offset)
        self.sample_ends = np.cumsum(np.maximum(0, lengths - last_offset))
        if not len(self):
            raise ValueError("No LIBERO episode is long enough for the configured prediction horizon")

        self.task_conditions = None
        self.instruction_features = None
        language = language_settings(config)
        if load_task_conditions and not self.reference_feedback:
            if self.stats_path is None or not self.stats_path.is_file():
                raise FileNotFoundError(
                    f"Missing {self.stats_path}. Run python -m utils.prepare_libero with the training config first."
                )
            if config.model.use_task_cond:
                self.task_conditions = self._load_task_conditions()
            if language is not None:
                features, masks = InstructionEncoder(language).encode(list(self.task_names.values()))
                self.instruction_features = dict(zip(self.task_names, zip(features, masks)))

    @staticmethod
    def _read_vectors(column, dimension):
        array = column.combine_chunks()
        if not np.all(pc.list_value_length(array).to_numpy() == dimension):
            raise ValueError(f"Expected vectors of length {dimension} in LeRobot data")
        values = array.flatten().to_numpy().reshape(-1, dimension)
        if not np.isfinite(values).all():
            raise ValueError("Found non-finite action or state values in LeRobot data")
        return torch.tensor(values, dtype=torch.float32)

    def _load_task_conditions(self):
        with self.stats_path.open() as f:
            prepared = json.load(f)['libero']
        if (prepared['camera_names'] != self.camera_names
                or prepared['image_size'] != list(self.image_size)
                or prepared['task_names'] != {str(task): name for task, name in self.task_names.items()}):
            raise ValueError("Prepared LIBERO task conditions do not match this dataset or camera configuration")
        return {task: torch.tensor(prepared['task_conditions'][str(task)], dtype=torch.float32)
                for task in self.task_names}

    def _get_decoder(self, path):
        if path not in self.decoders:
            self.decoders[path] = VideoDecoder(path, seek_mode='approximate', num_ffmpeg_threads=1)
            if len(self.decoders) > 8:
                self.decoders.popitem(last=False)
        self.decoders.move_to_end(path)
        return self.decoders[path]

    def read_images(self, episode, frame_offsets):
        """Return ImageNet-normalized images as (time, views, 3, H, W)."""
        views = []
        for camera in self.camera_names:
            prefix = f'videos/{camera}/'
            path = self.root / self.video_path.format(
                video_key=camera,
                chunk_index=episode[prefix + 'chunk_index'],
                file_index=episode[prefix + 'file_index'],
            )
            start = episode[prefix + 'from_timestamp']
            timestamps = [start + offset / self.fps for offset in frame_offsets]
            decoder = self._get_decoder(path)
            indices = [round(timestamp * decoder.metadata.average_fps) for timestamp in timestamps]
            frames = decoder.get_frames_at(indices)
            expected = torch.tensor(timestamps, dtype=frames.pts_seconds.dtype)
            if torch.any((frames.pts_seconds - expected).abs() >= 0.5 / self.fps):
                raise ValueError(f"Video timestamps for episode {episode['episode_index']} differ from {path}")
            views.append(frames.data)

        return preprocess_images(torch.stack(views, dim=1), self.image_size)

    def __len__(self):
        return int(self.sample_ends[-1])

    def sample_location(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode_idx = int(self.sample_ends.searchsorted(index, side='right'))
        previous_end = self.sample_ends[episode_idx - 1] if episode_idx else 0
        offset = int(index - previous_end)
        return episode_idx, offset

    def __getitem__(self, index):
        episode_idx, offset = self.sample_location(index)
        episode = self.episode_metadata[episode_idx]
        start = episode['dataset_from_index'] + offset

        frame_offsets = [offset]
        if self.use_future_feat:
            frame_offsets.append(offset + self.future_offset)
        images = self.read_images(episode, frame_offsets)
        sample = {
            'state': self.states[start:start + 1],
            'action_sequence': self.actions[start:start + self.action_chunk_size],
            'pixel_values': images[0],
        }
        if self.use_future_feat:
            sample['future_pixel_values'] = images[1]
        if self.task_conditions is not None:
            sample['task_cond'] = self.task_conditions[self.episode_tasks[episode_idx]]
        if self.instruction_features is not None:
            features, mask = self.instruction_features[self.episode_tasks[episode_idx]]
            sample['language_tokens'] = features
            sample['language_mask'] = mask
        if self.reference_feedback:
            sample['state_sequence'] = self.states[start:start + self.action_chunk_size + 1]
            sample['task_id'] = torch.tensor(self.task_indices[self.episode_tasks[episode_idx]], dtype=torch.long)
        return sample
