import os
import sys
import torch
import logging
import argparse
import json
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataloader.dataset import collate_fn, create_dataset
from utils.train_utils import count_parameters


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def load_config(config_path):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    return OmegaConf.load(config_path)


class LossLogger:
    def __init__(self, log_dir="log/loss"):
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.log_file = os.path.join(log_dir, f"train_loss_{timestamp}.csv")
        with open(self.log_file, 'w') as f:
            f.write("Epoch,Step,Global_Step,Loss\n")

    def log(self, epoch, step, global_step, loss):
        with open(self.log_file, 'a') as f:
            f.write(f"{epoch},{step},{global_step},{loss:.6f}\n")


def build_train_config_from_yaml(cfg):
    """Extract the training-parameter dict needed by VLAWrapper from OmegaConf cfg.training"""
    t = cfg.training
    ff = cfg.model.get('future_feat', {})
    return {
        'time_mu': t.time_mu,
        'time_sigma': t.time_sigma,
        'use_vel_weight': t.use_vel_weight,
        'vel_weight_alpha': t.vel_weight_alpha,
        'vel_weight_sigma': t.vel_weight_sigma,
        'use_future_feat': ff.get('enabled', False) if ff else False,
        'lambda_future_feat': t.get('lambda_future_feat', 0.0),
    }


def start_swanlab(config, timestamp, dataset, batches_per_epoch, *, data_summary=None):
    settings = config.get('swanlab', {})
    mode = settings.get('mode', 'online')
    if not settings.get('enabled', False) or mode == 'disabled':
        return nullcontext()

    try:
        import swanlab
    except ModuleNotFoundError as exc:
        if exc.name != 'swanlab':
            raise
        raise RuntimeError("SwanLab is enabled. Install it with `pip install 'swanlab>=0.10.0'`.") from exc

    return swanlab.init(
        project=settings.get('project', 'LiLa-WAM'),
        name=settings.get('experiment_name') or f'sft_{timestamp}',
        workspace=settings.get('workspace'),
        tags=list(settings.get('tags') or []),
        mode=mode,
        log_dir=settings.get('log_dir', './swanlog'),
        config={
            'training': OmegaConf.to_container(config.training, resolve=True),
            'common': OmegaConf.to_container(config.common, resolve=True),
            'data_mode': config.dataset.get('data_mode', 'all'),
            'image_size': list(config.dataset.image_size),
            'episodes': len(dataset.episode_metadata),
            'frames': len(dataset),
            'batches_per_epoch': batches_per_epoch,
            **(data_summary or {}),
        },
    )


def build_model(config, train_dataset, device, dtype, norm_stats_path, *, norm_stats=None):
    if config.model.get('architecture') == 'reference_feedback':
        from models.reference_feedback import ReferenceFeedbackPolicy

        config.dataset.task_names = list(train_dataset.task_names.values())
        model = ReferenceFeedbackPolicy(config).to(device)
        count_parameters(model, model_name="Reference Feedback Policy")
        return model, model

    from models.model_runner import ModelFactory, VLAWrapper

    is_libero = config.dataset.get('type') == 'libero'
    is_kinova = config.dataset.get('type') == 'kinova'
    logger.info(">>> Initializing VLA (DINOv3)")

    vision_encoder, dino_hidden_size, num_register_tokens, patch_size = ModelFactory.create_vision_encoder(
        config.model.vision_encoder.checkpoint_path,
        dtype, device,
    )

    feat_layers = list(config.model.vision_encoder.feat_layers)
    num_dino_layers = len(feat_layers)

    # Task condition vector dim (uses DINOv3 hidden_size; controlled by use_task_cond)
    use_task_cond = config.model.get('use_task_cond', False)
    task_cond_dim = dino_hidden_size if use_task_cond else None
    task_cond_location = (f"file={norm_stats_path}" if is_libero
                          else f"dir={config.dataset.get('task_cond_dir', None)}")
    logger.info(f"Task Condition: {'ENABLED' if use_task_cond else 'DISABLED'}"
                + (f" (dim={task_cond_dim}, {task_cond_location})" if use_task_cond else ""))

    # Future feature prediction config (logging)
    ff_cfg = config.model.get('future_feat', {})
    use_future_feat = ff_cfg.get('enabled', False) if ff_cfg else False
    logger.info(f"Future-Feat Pred: {'ENABLED' if use_future_feat else 'DISABLED'}"
                + (f" (target_layer={ff_cfg.get('target_layer', -1)}, "
                   f"lambda={config.training.get('lambda_future_feat', 0.0)})" if use_future_feat else ""))

    action_model = ModelFactory.create_action_model(
        config,
        dino_hidden_size=dino_hidden_size,
        num_dino_layers=num_dino_layers,
        task_cond_dim=task_cond_dim,
        patch_size=patch_size,
    )

    action_model.to(device, dtype=torch.float32 if is_kinova else dtype)
    action_model.train()

    count_parameters(action_model, model_name="Action Model (Trainable)")

    train_config_dict = build_train_config_from_yaml(config)

    model = VLAWrapper(
        vision_encoder=vision_encoder,
        action_model=action_model,
        time_sampler=config.training.time_sampler,
        feat_layers=feat_layers,
        include_cls_register=config.model.vision_encoder.include_cls_register,
        num_register_tokens=num_register_tokens,
        device=device,
        dtype=dtype,
        norm_stats_path=norm_stats_path,
        train_config=train_config_dict,
        future_feat_target_layer=ff_cfg.get('target_layer', -1) if ff_cfg else -1,
        norm_stats_key=config.dataset.type if is_libero or is_kinova else 'robotwin2',
        norm_stats=norm_stats,
    )
    return action_model, model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a robot manipulation policy")
    parser.add_argument("--config", type=str, default="./configs/robotwin_all.yaml",
                        help="Path to config file")
    parser.add_argument("--transport_slots", type=int, default=None,
                        help="Override model.future_feat.transport_slots (0: baseline, positive: patch transport)")
    parser.add_argument("--norm_stats_path", type=str, default=None,
                        help="Override the dataset's prepared statistics path")
    parser.add_argument("--save_dir", type=str, default="./checkpoints_vla",
                        help="Directory to save checkpoints")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume training from after an interruption "
                             "(restores model + optimizer + scheduler + epoch, continues the "
                             "lr schedule saved in the checkpoint)")
    parser.add_argument("--init_from", type=str,
                        default=None,
                        help="Path to checkpoint to initialize model weights from "
                             "Only model weights "
                             "are loaded; optimizer and lr scheduler start fresh from --config. "
                             "Mutually exclusive with --resume.")
    args = parser.parse_args()

    if args.resume and args.init_from:
        raise ValueError("--resume and --init_from are mutually exclusive: "
                         "--resume continues an interrupted run (inherits its lr schedule), "
                         "--init_from starts a new stage with a fresh lr schedule.")

    # =========================================================================
    # 1. Environment / Config
    # =========================================================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = load_config(args.config)
    is_libero = config.dataset.get('type') == 'libero'
    is_kinova = config.dataset.get('type') == 'kinova'
    use_exact_update_count = is_libero or is_kinova
    init_from = args.init_from or (config.training.get('init_from') if is_kinova and not args.resume else None)
    if is_kinova and args.init_from:
        config.training.init_from = args.init_from
    is_reference_feedback = config.model.get('architecture') == 'reference_feedback'
    if is_reference_feedback and not is_libero:
        parser.error('Reference feedback requires the LIBERO dataset')
    if is_reference_feedback and (args.transport_slots is not None or args.norm_stats_path is not None):
        parser.error('Reference feedback uses physical state units and has no patch transport branch')
    if is_kinova and args.norm_stats_path is not None:
        parser.error('Kinova derives normalization from its training split')
    use_bf16 = not is_reference_feedback and device.type == 'cuda' and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    logger.info(f"Using device: {device}, Precision: {dtype}")

    if 'seed' in config.training:
        torch.manual_seed(config.training.seed)
    norm_stats_path = args.norm_stats_path or './utils/stat-500-all.json'
    if is_libero and not is_reference_feedback:
        if args.norm_stats_path is not None:
            config.dataset.norm_stats_path = args.norm_stats_path
        norm_stats_path = os.path.expanduser(config.dataset.norm_stats_path)
    if args.transport_slots is not None:
        config.model.future_feat.transport_slots = args.transport_slots
    eval_enabled = is_libero and config.get('evaluation', {}).get('enabled', False)
    if eval_enabled:
        from utils.async_libero_eval import AsyncLiberoEvaluator
        from utils.eval_libero import validate_settings

        validate_settings(config)
    tracking = config.get('swanlab', {})
    log_every_n_steps = tracking.get('log_every_n_steps', 20)
    if tracking.get('enabled', False) and tracking.get('mode') != 'disabled':
        if type(log_every_n_steps) is not int or log_every_n_steps < 1:
            raise ValueError('swanlab.log_every_n_steps must be a positive integer')

    # Training hyperparameters
    epochs = config.training.epochs
    grad_accum_steps = config.training.grad_accum_steps
    save_interval_epoch = config.training.save_interval_epoch
    batch_size = config.training.batch_size
    grad_clip_norm = config.training.grad_clip_norm
    lr = config.training.learning_rate
    lr_min = config.training.lr_min

    if lr_min > lr:
        logger.warning(f"lr_min ({lr_min}) > learning_rate ({lr}): "
                       f"CosineAnnealingLR will RAISE the lr towards lr_min instead of decaying. "
                       f"Check your config.")

    logger.info(f"Epochs: {epochs} | Batch: {batch_size} | "
                f"grad_accum: {grad_accum_steps} | save_every: {save_interval_epoch} ep")
    logger.info(f"LR schedule: CosineAnnealingLR {lr:.2e} -> {lr_min:.2e}")
    use_future_feat = config.model.get('future_feat', {}).get('enabled', False)
    if not is_reference_feedback:
        logger.info(f"DINOv3 feat_layers: {list(config.model.vision_encoder.feat_layers)} | "
                    f"include_cls_register: {config.model.vision_encoder.include_cls_register}")
        logger.info(f"Vel-Weight: {'ENABLED' if config.training.use_vel_weight else 'DISABLED'}")

    # =========================================================================
    # 2. Dataset / DataLoader
    # =========================================================================
    train_dataset = create_dataset(config, val=False)
    kinova_norm_stats = None
    kinova_tracking = None
    sampler = None
    sampler_seed = config.training.get('seed', 0)
    if is_kinova:
        kinova_norm_stats, weights, quiet, protected = train_dataset.training_inputs(config)
        steps_per_epoch = config.training.steps_per_epoch
        if type(steps_per_epoch) is not int or steps_per_epoch < 1:
            raise ValueError('Kinova training.steps_per_epoch must be a positive integer')
        sampler = WeightedRandomSampler(
            weights, steps_per_epoch * batch_size * grad_accum_steps,
            replacement=True, generator=torch.Generator(),
        )
        expected_quiet_share = (quiet - protected) * config.dataset.sampling.stationary_weight / weights.sum().item()
        kinova_tracking = {
            'effective_batch_size': batch_size * grad_accum_steps,
            'optimizer_steps_per_epoch': steps_per_epoch,
            'total_optimizer_steps': epochs * steps_per_epoch,
            'sampling': {
                **OmegaConf.to_container(config.dataset.sampling, resolve=True),
                'quiet_anchors': quiet,
                'protected_quiet_anchors': protected,
                'expected_unprotected_quiet_fraction': expected_quiet_share,
            },
        }
        logger.info("Kinova sampler: %d episodes, %d anchors, %d quiet (%d protected), "
                    "%.1f%% expected draws from unprotected quiet anchors",
                    len(train_dataset.episode_ids), len(train_dataset), quiet, protected,
                    100 * expected_quiet_share)

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=config.system.num_workers,
        pin_memory=config.system.pin_memory,
        collate_fn=collate_fn,
        drop_last=True,
        persistent_workers=use_exact_update_count and config.system.num_workers > 0,
    )
    logger.info(f"Dataset Size: {len(train_dataset)} | Batches per Epoch: {len(train_dataloader)}")
    schedule_steps_per_epoch = len(train_dataloader)
    if use_exact_update_count:
        schedule_steps_per_epoch //= grad_accum_steps
        if schedule_steps_per_epoch == 0:
            raise ValueError("Training needs at least one complete optimizer update per epoch")
        logger.info("Optimizer updates: %d per epoch, %d total | Effective batch size: %d",
                    schedule_steps_per_epoch, epochs * schedule_steps_per_epoch, batch_size * grad_accum_steps)

    # =========================================================================
    # 3. Model
    # =========================================================================
    action_model, model = build_model(
        config, train_dataset, device, dtype, norm_stats_path, norm_stats=kinova_norm_stats,
    )

    # =========================================================================
    # 4. Optimizer / Scheduler
    # =========================================================================
    params = action_model.parameters()
    if is_kinova:
        from models.model_runner import KINOVA_NEW_PROJECTIONS

        shared, projections = [], []
        for name, parameter in action_model.named_parameters():
            group = projections if name.startswith(KINOVA_NEW_PROJECTIONS) else shared
            group.append(parameter)
        params = [{'params': shared}, {'params': projections, 'lr': config.training.projection_learning_rate}]
    optimizer = AdamW(
        params,
        lr=lr,
        betas=tuple(config.training.betas),
        weight_decay=config.training.weight_decay,
    )

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=epochs * schedule_steps_per_epoch,
        eta_min=lr_min,
    )

    # =========================================================================
    # 5. Load checkpoint: --init_from (new stage) or --resume (interrupted run)
    # =========================================================================
    start_epoch = 0
    global_step = 0

    if init_from:
        # New training stage (e.g. stage-2 low-lr phase): load ONLY model weights.
        # Optimizer/scheduler stay fresh so the lr schedule restarts from --config.
        if not os.path.exists(init_from):
            raise FileNotFoundError(f"Init checkpoint not found: {init_from}")

        logger.info(f">>> Initializing weights from {init_from} "
                    f"(fresh optimizer + lr schedule from config)")
        ckpt = torch.load(init_from, map_location='cpu', weights_only=False, mmap=is_kinova)
        if is_reference_feedback and ckpt.get('task_names') != list(config.dataset.task_names):
            raise ValueError('Checkpoint task names differ from the training dataset')

        weights = ckpt['model_state_dict']
        if is_kinova and 'kinova_norm_stats' not in ckpt:
            from models.model_runner import load_kinova_initial_weights

            msg = load_kinova_initial_weights(action_model, weights)
            logger.info("Initialized Kinova projections: %s", ", ".join(msg.missing_keys))
        elif is_kinova:
            if ckpt['kinova_norm_stats'] != kinova_norm_stats:
                raise ValueError('Checkpoint Kinova normalization or training episodes differ from this run')
            msg = action_model.load_state_dict(weights)
        elif not is_reference_feedback and action_model.language_conditioner is not None:
            msg = action_model.load_initial_weights(weights)
        else:
            msg = action_model.load_state_dict(weights)
        logger.info(f"Model loaded (init_from epoch={ckpt.get('epoch', '?')}). "
                    f"missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)}")
        logger.info(f"Starting new stage: lr={lr:.2e} -> {lr_min:.2e}, epochs={epochs}")
        del ckpt, weights

    if args.resume:
        if not os.path.exists(args.resume):
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")

        logger.info(f">>> Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location='cpu', weights_only=False)
        if is_kinova and ckpt.get('kinova_norm_stats') != kinova_norm_stats:
            raise ValueError('Checkpoint Kinova normalization or training episodes differ from this run')
        if is_reference_feedback and ckpt.get('task_names') != list(config.dataset.task_names):
            raise ValueError('Checkpoint task names differ from the training dataset')

        msg = action_model.load_state_dict(ckpt['model_state_dict'], strict=True)
        logger.info(f"Model loaded. missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)}")

        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)

        if 'scheduler_state_dict' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        else:
            steps_done = ckpt['epoch'] * schedule_steps_per_epoch
            for _ in range(steps_done):
                scheduler.step()
            logger.warning("Old checkpoint without scheduler_state_dict; "
                           "scheduler advanced manually (lr may drift slightly).")

        start_epoch = ckpt['epoch']
        updates_done = start_epoch * schedule_steps_per_epoch
        if not use_exact_update_count:
            updates_done //= grad_accum_steps
        global_step = ckpt.get('global_step', updates_done)
        logger.info(f"Resumed at epoch={start_epoch}, global_step={global_step}, "
                    f"lr={optimizer.param_groups[0]['lr']:.2e}")
        del ckpt

    # =========================================================================
    # 6. Training Loop
    # =========================================================================
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_save_dir = os.path.join(args.save_dir, f"sft_{timestamp}")
    os.makedirs(run_save_dir, exist_ok=True)

    OmegaConf.save(config, os.path.join(run_save_dir, "config.yaml"))
    if is_kinova:
        with (Path(run_save_dir) / 'norm_stats.json').open('w', encoding='utf-8') as f:
            json.dump({'kinova': kinova_norm_stats}, f, indent=2, allow_nan=False)
    logger.info(f"Checkpoints will be saved to: {run_save_dir}")

    loss_logger = LossLogger(log_dir=run_save_dir if is_kinova else "log/loss")

    first_optimizer_step = global_step + 1
    evaluation = AsyncLiberoEvaluator(config.evaluation, run_save_dir) if eval_enabled else nullcontext()
    tracking_run = start_swanlab(
        config, timestamp, train_dataset, len(train_dataloader), data_summary=kinova_tracking,
    )
    with tracking_run as swan_run, evaluation as evaluator:
        for epoch in range(start_epoch, epochs):
            model.train()
            if is_kinova:
                model.vision_encoder.eval()
                sampler.generator.manual_seed(sampler_seed + epoch)
            epoch_loss = 0.0
            update_loss = update_action_loss = update_future_loss = 0.0
            optimizer.zero_grad()
            start_time = time.time()

            for step, batch in enumerate(train_dataloader):
                with torch.amp.autocast('cuda', dtype=dtype, enabled=use_bf16):
                    loss, info_dic = model(batch)
                    loss = loss / grad_accum_steps

                loss.backward()

                current_step_loss = loss.item() * grad_accum_steps
                epoch_loss += current_step_loss
                if swan_run is not None:
                    update_loss += current_step_loss
                    update_action_loss += info_dic['loss_mse']
                    update_future_loss += info_dic['loss_future_feat']

                if (step + 1) % grad_accum_steps != 0:
                    continue

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    action_model.parameters(), max_norm=grad_clip_norm, error_if_nonfinite=is_kinova,
                )
                update_lr = optimizer.param_groups[0]['lr']
                projection_lr = optimizer.param_groups[1]['lr'] if is_kinova else None
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                loss_logger.log(epoch + 1, step + 1, global_step, current_step_loss)
                if evaluator is not None:
                    evaluator.poll(swan_run)

                if swan_run is not None:
                    if global_step == first_optimizer_step or global_step % log_every_n_steps == 0:
                        metrics = {
                            'train/loss': update_loss / grad_accum_steps,
                            'train/action_loss': update_action_loss / grad_accum_steps,
                            'train/learning_rate': update_lr,
                            'train/grad_norm': grad_norm.item(),
                        }
                        if use_future_feat:
                            metrics['train/future_feature_loss'] = update_future_loss / grad_accum_steps
                        if projection_lr is not None:
                            metrics['train/projection_learning_rate'] = projection_lr
                        swan_run.log(metrics, step=global_step)
                    update_loss = update_action_loss = update_future_loss = 0.0

                if global_step % 20 == 0:
                    current_lr = optimizer.param_groups[0]['lr']
                    log_msg = (
                        f"Epoch [{epoch+1}/{epochs}] "
                        f"Step [{step+1}/{len(train_dataloader)}] "
                        f"Loss: {info_dic['loss_mse']:.4f} "
                        f"LR: {current_lr:.2e} "
                    )
                    if use_future_feat:
                        log_msg += f"FutureFeat: {info_dic.get('loss_future_feat', 0.0):.4f} "
                    if is_reference_feedback:
                        log_msg += f"Reference: {info_dic['loss_reference']:.4f} "
                    logger.info(log_msg)

            avg_loss = epoch_loss / len(train_dataloader)
            elapsed = time.time() - start_time
            logger.info(f"=== Epoch {epoch+1} Completed. Avg Loss: {avg_loss:.4f} | Time: {elapsed:.1f}s ===")
            if swan_run is not None and tracking.get('log_epoch', True):
                swan_run.log({'epoch/index': epoch + 1, 'epoch/loss': avg_loss,
                              'epoch/seconds': elapsed}, step=global_step)

            ckpt_path = None
            if (epoch + 1) % save_interval_epoch == 0 or (epoch + 1) == epochs:
                ckpt_name = f"checkpoint_epoch_{epoch+1}.pt"
                ckpt_path = os.path.join(run_save_dir, ckpt_name)
                save_dict = {
                    'epoch': epoch + 1,
                    'global_step': global_step,
                    'model_state_dict': action_model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'loss': avg_loss,
                }
                if is_reference_feedback:
                    save_dict['task_names'] = list(config.dataset.task_names)
                if is_kinova:
                    save_dict['kinova_norm_stats'] = kinova_norm_stats
                    with TemporaryDirectory(dir=run_save_dir) as staging:
                        partial = Path(staging) / ckpt_name
                        torch.save(save_dict, partial)
                        partial.replace(ckpt_path)
                else:
                    torch.save(save_dict, ckpt_path)
                logger.info(f"Saved checkpoint to {ckpt_path}")
            if evaluator is not None:
                evaluator.submit(epoch + 1, global_step, action_model, ckpt_path)
                evaluator.poll(swan_run)

        if evaluator is not None:
            evaluator.finish(swan_run)

    logger.info("Training Complete.")
