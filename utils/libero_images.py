"""Image preprocessing shared by LIBERO training and rollout."""

import torch
from torch.nn import functional as F


def preprocess_images(images, image_size):
    """Resize uint8 RGB images (..., 3, H, W) and apply ImageNet normalization."""
    width, height = image_size
    leading_dims = images.shape[:-3]
    images = images.reshape(-1, *images.shape[-3:]).to(torch.float32).div_(255)
    images = F.interpolate(images, size=(height, width), mode='bilinear', align_corners=False, antialias=True)
    mean = images.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = images.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return images.sub_(mean).div_(std).reshape(*leading_dims, 3, height, width)
