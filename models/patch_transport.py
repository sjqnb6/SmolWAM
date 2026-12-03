import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchTransport(nn.Module):
    """Predict a backward displacement field and read it into each action step."""

    def __init__(self, feature_dim, hidden_dim, action_dim, grid_shape, num_slots):
        super().__init__()
        self.grid_shape = grid_shape
        height, width = grid_shape
        y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
        # grid_sample coordinates at patch centres for align_corners=False.
        self.register_buffer("patch_xy", torch.stack((x, y), dim=-1), persistent=False)
        self.register_buffer("grid_wh", torch.tensor([width, height]), persistent=False)

        key_dim = min(64, hidden_dim)
        self.scale = key_dim ** -0.5
        self.patch_key = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, key_dim))
        self.position_key = nn.Linear(2, key_dim, bias=False)
        self.context_key = nn.Linear(hidden_dim, key_dim)
        self.slot_queries = nn.Parameter(torch.randn(num_slots, key_dim) * 0.02)
        self.slot_mask = nn.Linear(key_dim, key_dim)
        self.slot_displacement = nn.Linear(key_dim, 2)

        self.read_heads = 4
        self.read_query = nn.Linear(hidden_dim, self.read_heads * key_dim)
        self.action_update = nn.Linear(self.read_heads * 2, action_dim, bias=False)

    def centres(self):
        return (2 * self.patch_xy.float() + 1) / self.grid_wh - 1

    def forward(self, patches, context, action_tokens):
        positions = self.centres().reshape(1, -1, 2).to(patches.dtype)
        patch_keys = self.patch_key(patches) + self.position_key(positions)
        context_keys = self.context_key(context)
        weights = (self.slot_queries @ context_keys.transpose(1, 2) * self.scale).softmax(dim=-1)
        slots = self.slot_queries + weights @ context_keys

        # The additional background slot has zero displacement and zero mask logit.
        logits = patch_keys @ self.slot_mask(slots).transpose(1, 2) * self.scale
        masks = F.pad(logits, (0, 1)).softmax(dim=-1)[..., :-1]
        field = masks @ (2 * self.slot_displacement(slots).tanh())

        # Each action step reads displacements at several learned image regions.
        b, steps, _ = action_tokens.shape
        queries = self.read_query(action_tokens).reshape(b, steps * self.read_heads, -1)
        region_weights = (queries @ patch_keys.transpose(1, 2) * self.scale).softmax(dim=-1)
        local_motion = (region_weights @ field).reshape(b, steps, self.read_heads * 2)
        return self.action_update(local_motion), field

    def warp(self, patches, field):
        """Sample the source patch grid at predicted coordinates for each future patch."""
        b, _, channels = patches.shape
        height, width = self.grid_shape
        features = patches.transpose(1, 2).reshape(b, channels, height, width)
        grid = self.centres() + field.float().reshape(b, height, width, 2)
        warped = F.grid_sample(features.float(), grid, padding_mode="border", align_corners=False)
        return warped.flatten(2).transpose(1, 2)
