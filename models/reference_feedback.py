"""A visual policy that plans references for a fast proprioceptive controller."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class ReferencePlan(NamedTuple):
    anchor: torch.Tensor
    reference: torch.Tensor
    nominal: torch.Tensor
    gains: torch.Tensor
    gripper_logits: torch.Tensor


def relative_rotation(target, current):
    """Shortest rotation vector for R_target @ R_current.T in world axes."""
    target_angle = torch.linalg.vector_norm(target, dim=-1, keepdim=True)
    current_angle = torch.linalg.vector_norm(current, dim=-1, keepdim=True)
    target_xyz = 0.5 * target * torch.sinc(target_angle / (2 * torch.pi))
    current_xyz = 0.5 * current * torch.sinc(current_angle / (2 * torch.pi))
    target_w = torch.cos(0.5 * target_angle)
    current_w = torch.cos(0.5 * current_angle)
    xyz = current_w * target_xyz - target_w * current_xyz - torch.linalg.cross(target_xyz, current_xyz)
    w = target_w * current_w + (target_xyz * current_xyz).sum(dim=-1, keepdim=True)
    xyz = torch.where(w < 0, -xyz, xyz)
    sine = torch.linalg.vector_norm(xyz, dim=-1, keepdim=True)
    scale = 2 * torch.atan2(sine, w.abs()) / sine.clamp_min(1e-6)
    return xyz * torch.where(sine < 1e-6, 2.0, scale)


class ReferenceFeedbackPolicy(nn.Module):
    def __init__(self, config):
        super().__init__()
        horizon = config.common.action_chunk_size
        stride = config.model.waypoint_stride
        if (type(horizon) is not int or type(stride) is not int
                or stride < 1 or horizon < stride or horizon % stride):
            raise ValueError('The plan horizon must be a positive multiple of waypoint_stride')
        if (config.common.action_dim, config.common.state_dim) != (7, 8):
            raise ValueError('Reference feedback expects LIBERO OSC_POSE actions and an 8D robot state')
        self.horizon = horizon
        self.stride = stride
        self.waypoints = horizon // stride
        self.reference_loss_weight = config.training.reference_loss_weight
        # Maximum translation and rotation increments for LIBERO's OSC_POSE input.
        self.register_buffer('pose_scale', torch.tensor([0.05] * 3 + [0.5] * 3))
        self.register_buffer('state_scale', torch.tensor([0.5] * 3 + [torch.pi] * 3 + [0.04] * 2))

        layers = []
        in_channels = 3
        for channels in (32, 48, 96, 128):
            layers.extend((nn.Conv2d(in_channels, channels, 3, stride=2, padding=1, bias=False),
                           nn.GroupNorm(8, channels), nn.SiLU()))
            in_channels = channels
        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(4), nn.Flatten())
        self.task_embedding = nn.Embedding(len(config.dataset.task_names), 32)
        width = config.model.hidden_size
        features = len(config.dataset.camera_names) * 4 * 4 * in_channels
        self.context = nn.Sequential(nn.Linear(features + 8 + 32, width), nn.LayerNorm(width),
                                     nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.waypoint_head = nn.Linear(width, self.waypoints * 6)
        self.gain_head = nn.Linear(width, 6)
        self.gripper_head = nn.Linear(width, horizon)
        self.phase_embedding = nn.Parameter(torch.zeros(horizon, 16))
        self.nominal_head = nn.Sequential(nn.Linear(width + 6 + 16, width), nn.SiLU(), nn.Linear(width, 6))

    def plan(self, images, state, task_id):
        batch_size = state.shape[0]
        visual = self.encoder(images.flatten(0, 1)).reshape(batch_size, -1)
        context = self.context(torch.cat((visual, state / self.state_scale, self.task_embedding(task_id)), dim=-1))
        waypoints = self.waypoint_head(context).reshape(batch_size, self.waypoints, 6)
        waypoints = F.pad(waypoints, (0, 0, 1, 0))
        reference = F.interpolate(waypoints.transpose(1, 2), size=self.horizon + 1,
                                  mode='linear', align_corners=True).transpose(1, 2)
        velocity = reference.diff(dim=1)
        inputs = (context[:, None].expand(-1, self.horizon, -1), velocity,
                  self.phase_embedding[None].expand(batch_size, -1, -1))
        nominal = velocity + self.nominal_head(torch.cat(inputs, dim=-1))
        gains = 0.2 + 0.6 * self.gain_head(context).sigmoid()
        return ReferencePlan(state[:, None, :6], reference, nominal, gains, self.gripper_head(context))

    def relative_pose(self, state, anchor):
        position = state[..., :3] - anchor[..., :3]
        rotation = relative_rotation(state[..., 3:6], anchor[..., 3:6])
        return torch.cat((position, rotation), dim=-1) / self.pose_scale

    def motion(self, plan, state, steps, *, use_feedback=True):
        nominal = plan.nominal[:, steps]
        if not use_feedback:
            return nominal
        measured = self.relative_pose(state, plan.anchor)
        reference = plan.reference[:, steps]
        position_error = reference[..., :3] - measured[..., :3]
        angle_scale = self.pose_scale[3:]
        rotation_error = relative_rotation(reference[..., 3:] * angle_scale, measured[..., 3:] * angle_scale)
        error = torch.cat((position_error, rotation_error / angle_scale), dim=-1)
        return nominal + plan.gains[:, None] * error

    def forward(self, batch):
        device = self.pose_scale.device
        states = batch['state_sequence'].to(device)
        actions = batch['action_sequence'].to(device)
        plan = self.plan(batch['pixel_values'].to(device), states[:, 0], batch['task_id'].to(device))
        prediction = self.motion(plan, states[:, :-1], slice(0, self.horizon))
        motion_loss = F.mse_loss(prediction, actions[..., :6])
        gripper_loss = F.binary_cross_entropy_with_logits(plan.gripper_logits, actions[..., 6])
        target = self.relative_pose(states[:, self.stride::self.stride], plan.anchor)
        reference_loss = F.smooth_l1_loss(plan.reference[:, self.stride::self.stride], target, beta=0.2)
        loss = motion_loss + gripper_loss + self.reference_loss_weight * reference_loss
        return loss, {'loss_mse': motion_loss.item(), 'loss_reference': reference_loss.item()}
