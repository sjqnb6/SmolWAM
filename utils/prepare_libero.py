"""Compute min/max statistics and dual-view task conditions for LIBERO training."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from dataloader.libero import LiberoLeRobotDataset
from models.model_runner import ModelFactory


@torch.inference_mode()
def compute_task_conditions(dataset, config, device, batch_size):
    dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float32
    checkpoint = config.model.vision_encoder.checkpoint_path
    encoder, hidden_size, _, _ = ModelFactory.create_vision_encoder(checkpoint, dtype, device)
    sums = {task: torch.zeros(hidden_size) for task in dataset.task_names}
    counts = Counter()

    for start in tqdm(range(0, len(dataset.episode_metadata), batch_size), desc='Computing LIBERO VTT'):
        episodes = dataset.episode_metadata[start:start + batch_size]
        pixels = torch.stack([
            dataset.read_images(ep, [0, ep['dataset_to_index'] - ep['dataset_from_index'] - 1])
            for ep in episodes
        ])
        outputs = encoder(pixel_values=pixels.flatten(0, 2).to(device, dtype), return_dict=True)
        cls = outputs.last_hidden_state[:, 0].float().cpu()
        cls = cls.reshape(len(episodes), 2, len(dataset.camera_names), hidden_size)
        diffs = (cls[:, 1] - cls[:, 0]).mean(dim=1)
        for task, diff in zip(dataset.episode_tasks[start:start + len(episodes)], diffs):
            sums[task] += diff
            counts[task] += 1

    return {task: (total / counts[task]).tolist() for task, total in sums.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='./configs/libero_all.yaml')
    parser.add_argument('--device', help='Device for the frozen DINOv3 encoder')
    parser.add_argument('--batch-size', type=int, default=4, help='Number of episodes per DINOv3 batch')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')

    config = OmegaConf.load(args.config)
    if config.dataset.type != 'libero':
        parser.error('--config must use dataset.type: libero')
    dataset = LiberoLeRobotDataset(config, load_task_conditions=False)
    result = {
        'action': {'min': dataset.actions.amin(dim=0).tolist(), 'max': dataset.actions.amax(dim=0).tolist()},
        'state': {'min': dataset.states.amin(dim=0).tolist(), 'max': dataset.states.amax(dim=0).tolist()},
        'camera_names': dataset.camera_names,
        'image_size': list(dataset.image_size),
        'task_names': dataset.task_names,
    }
    if config.model.use_task_cond:
        device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        result['task_conditions'] = compute_task_conditions(dataset, config, device, args.batch_size)

    output = dataset.stats_path
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        temporary_path = Path(staging) / output.name
        with temporary_path.open('w', encoding='utf-8') as f:
            json.dump({'libero': result}, f, allow_nan=False)
        temporary_path.replace(output)
    print(f"Prepared {len(dataset.episode_metadata)} episodes, {len(dataset.task_names)} tasks: {output}")


if __name__ == '__main__':
    main()
