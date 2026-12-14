# LiLa-WAM: Lightweight Latent Reasoning World-Action Model for Robot Manipulation

Official implementation of **LiLa-WAM**, a lightweight world-action model that is trainable on a **single consumer-grade GPU (24 GB)**.

&gt; 📄 Paper: [arXiv](https://arxiv.org/pdf/2608.03701). | 🌐 Project Page: [teee000.github.io/LiLa-WAM-page](https://teee000.github.io/LiLa-WAM-page/)

## Overview

LiLa-WAM achieves an average success rate of **90.48%** on the 50 RoboTwin 2.0 tasks under the clean setting, while remaining trainable on a **single RTX 5090** (~110 GPU hours for joint training on all 50 tasks). The full model contains **0.5B parameters**, of which only 0.2B are trainable.

Key features:

- 🪶 **Lightweight**: 0.5B parameters (0.2B trainable), trainable on a single 24 GB GPU
- 🔮 **World-action modeling**: latent future-state prediction coupled with action generation
- 🎯 **Visual Transition Tokens (VTT)**
- 🤖 **Evaluated on**: RoboTwin 2.0 (50 tasks), LIBERO, and real-robot experiments

<p align="center">
  <img src="assets/compare_robotwin.png" width="48%"/>
  <img src="assets/compare_libero.png" width="48%"/>
</p>
<p align="center">
  <em>Success rate vs. model parameters on RoboTwin 2.0 (left) and LIBERO (right).
  Bubble size denotes the number of parameters.</em>
</p>


<p align="center">
  <img src="assets/FrameWork.png" width="95%"/>
</p>
<p align="center">
  <em>LiLa-WAM Framework.</em>
</p>

## Installation


### Setup

1. Create and activate the conda environment:

```bash
conda create -n LiLaWAM python=3.10 -y
conda activate LiLaWAM
```

2. Install PyTorch (CUDA 12.8):

```bash
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
```

3. Install other dependencies:

```bash
pip install transformers==5.0.0rc0 omegaconf accelerate h5py
```

## Preparation

Our processed RoboTwin 2.0 dataset is available on ModelScope. Search for **`LiLa-WAM_RoboTwin2.0_50_task`** on [ModelScope](https://www.modelscope.cn) to download.

For **LIBERO**, we provide the dataset converted to **HDF5** format. Download it from [Libero](https://modelscope.cn/models/yangfan97/LiLa-WAM_Libero) on ModelScope.

LiLa-WAM uses the frozen **DINOv3 ViT-L/16** encoder:

- Model: `dinov3-vitl16-pretrain-lvd1689m`

- **`utils/clean_dataset_stationary.py`**
  Removes stationary segments (steps where the robot barely moves) from raw demonstrations.

### Normalization Statistics

- **`utils/calc_stat_remove_outlier.py`**
  Computes normalization statistics over the training dataset with outlier removal.
- **`utils/stat-500-all.json`**
  Pre-computed normalization statistics covering all 50 tasks, so you can start training directly without re-computing them.

## Configuration

Before training or evaluation, update the following paths in the configuration files under `configs/`:

| Field | Description |
|---|---|
| `dataset_dir` | Path to the training dataset |
| `task_cond_dir` | Path to the VTT embedding files |
| `model.vision_encoder.checkpoint_path` | Path to the pretrained DINOv3 checkpoint |


## Training Details (Two-Stage Learning Rate Schedule)

The default config (`configs/robotwin_all.yaml`) sets a total of **40 epochs** with a learning rate of **2e-4**. In practice, however, you do **not** need to train for all 40 epochs. We recommend a two-stage schedule:

**Stage 1 — Base training (LR = 2e-4):** Train for about **11–12 epochs**, then stop early. There is no need to complete the full 40 epochs.

```bash
python train.py --config ./configs/robotwin_all.yaml
```

**Stage 2 — Fine-tuning (LR = 4e-5):** Lower the learning rate to **4e-5** (edit `lr` in the config file) and train for another **3–4 epochs**.

> **Important:** For this stage, do **not** use `--resume`. `--resume` restores the optimizer and lr scheduler saved in the checkpoint and would continue the old 2e-4 schedule. Instead, use `--init_from` to load only the model weights from the Stage-1 checkpoint, so the optimizer and scheduler start fresh with the new learning rate:

```bash
python train.py --config ./configs/robotwin_all.yaml \
    --init_from ./checkpoints_vla/<stage1_checkpoint>.pt
```

- `--resume`: for recovering from an interruption — restores model + optimizer + scheduler + epoch, continuing the original lr schedule.
- `--init_from`: for stage switching — loads **model weights only**; optimizer and lr scheduler are rebuilt from `--config`. The two options are mutually exclusive.

### SwanLab tracking

Set `swanlab.enabled: true` in the training YAML to record loss, learning rate, gradient norm, and epoch duration. Set `project`, `experiment_name`, and `log_every_n_steps` in the same section. Metrics are recorded on the first optimizer update and then at the configured optimizer-step interval. Set `log_epoch: false` to skip epoch summaries.

For cloud logging, install `swanlab>=0.10.0`, run `swanlab login`, and use `mode: online`. For a local dashboard, install `swanlab[dashboard]>=0.10.0` and use `mode: local`. A training restart with `--resume` creates a new SwanLab experiment and reports the restored optimizer step.


## Evaluation on RoboTwin 2.0

**Please refer to [README_EVAL.md](README_EVAL.md) for detailed evaluation instructions**.

## Kinova Orange Block Training

From the repository root, train on the v3 dataset in `datasets/block_g`.

```bash
python train.py --config configs/kinova_block_g.yaml --save_dir outputs/kinova_block_g
```

The default run uses 50 training episodes, an effective batch of 64 (8 samples per microbatch and 8 accumulation steps), and 4,000 optimizer updates. It freezes DINOv3, loads the shared layers from the local LIBERO checkpoint, and initializes the Kinova action and state projections. The first run uses action supervision with VTT and future-feature supervision disabled.

The loader predicts 12 consecutive actions at 15 Hz. Each joint target is expressed relative to the joint position at the observation frame, in radians. The gripper target uses `0` for open and `1` for closed. The sampler gives quiet windows one third of the ordinary weight, with full weight near gripper transitions, during the approach dwell, and at the end of the hold. Set `dataset.sampling.stationary_weight` to `1.0` for the uniform sampling control. Both use the same episode split and update budget.

The Kinova config enables local SwanLab tracking in `swanlog/kinova_block_g`. It records the loss, gradient norm, learning rates for the shared layers and new projections, epoch timing, and sampling settings. Install `swanlab[dashboard]` in the training environment, then use `python -m swanlab watch ./swanlog/kinova_block_g` with the same interpreter to view the run. For an authenticated cloud run, set `swanlab.mode` to `online`.

Evaluate a saved checkpoint on the 10 held-out demonstrations.

```bash
python eval_kinova.py --checkpoint outputs/kinova_block_g/sft_TIMESTAMP/checkpoint_epoch_8.pt
```

Evaluation reports joint MAE in degrees, closure within the first three actions at the demonstrated closing frame, and premature closure on approach windows. The checkpoint contains the training-only normalization statistics. Evaluation reconstructs absolute joint targets using the same observation for all 12 offsets and reports offline metrics from recorded observations.

## LIBERO Language Conditioning

The [language-conditioned LIBERO policy](LIBERO_LANGUAGE.md) feeds frozen MiniLM
token features into the visual queries and task token of the LiLa-WAM policy.
The guide specifies the training and inference inputs, outputs, and paired evaluation setup.

## Reference Feedback Policy on LIBERO

The reference feedback policy is an experimental architecture for known LIBERO tasks.
A shared CNN and task embedding produce four relative end-effector waypoints, nominal
motion, diagonal feedback gains, and gripper logits in one forward pass. During the
next six simulator steps, the controller measures the end-effector pose at each step
and adds a correction to the nominal motion before sending the OSC_POSE command.
Training uses the recorded end-effector poses and robot actions from the dual-view
LeRobot dataset. The training run saves the task vocabulary in its config and checkpoint.

Set `dataset.dataset_dir` in [the model config](configs/libero_reference_feedback.yaml)
and train and evaluate with the existing entry points.

```bash
python train.py --config configs/libero_reference_feedback.yaml --save_dir outputs/reference_feedback
python eval_libero.py --checkpoint outputs/reference_feedback/sft_*/checkpoint_epoch_15.pt
```

Set `evaluation.use_state_feedback: false` in a copy of the saved run config and pass it
with `--config` to evaluate the same weights using their nominal motion alone.

## Checkpoints

Pre-trained weights on RoboTwin 2.0 (50 tasks) are available on ModelScope:
[ModelScope](https://www.modelscope.cn/models/yangfan97/LiLa-WAM_RoboTwin2_0)
[Google Drive](https://drive.google.com/drive/folders/15usxTjIyOTC4Fu2VNVoZ03efptM1mNFa?usp=drive_link)

## Citation

If you find this work useful, please consider citing:

```bibtex
@article{yang2026lila,
  title={LiLa-WAM: Lightweight Latent Reasoning World-Action Model for Robotic Manipulation},
  author={Yang, Fan and Su, Yuting and Wang, Xiaobo and You, Yuncheng and Fan, Fugui and Wu, Yuting and Wu, Minghui and Zhao, Chenxu and Ning, JiaHong and Jing, Peiguang},
  journal={arXiv preprint arXiv:2608.03701},
  year={2026}
}
```
