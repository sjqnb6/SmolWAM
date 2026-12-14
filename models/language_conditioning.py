"""Frozen instruction features and trainable conditioning for the LIBERO policy."""

import torch
from torch import nn
from torch.nn import functional as F


def language_settings(config):
    settings = config.model.get('language')
    if settings is not None and (config.dataset.get('type') != 'libero'
                                 or config.model.get('architecture') == 'reference_feedback'):
        raise ValueError('Language conditioning requires the LIBERO flow-matching policy')
    return settings


class InstructionEncoder:
    """Encode raw strings on CPU once per unique instruction."""

    def __init__(self, config):
        from transformers import AutoModel, AutoTokenizer

        self.max_tokens = config.max_tokens
        kwargs = {'revision': config.get('revision')}
        self.tokenizer = AutoTokenizer.from_pretrained(config.encoder, **kwargs)
        self.encoder = AutoModel.from_pretrained(config.encoder, use_safetensors=True, **kwargs)
        self.encoder.requires_grad_(False).eval()
        if self.encoder.config.hidden_size != config.feature_dim:
            raise ValueError('The instruction encoder hidden size must match model.language.feature_dim')

    @torch.no_grad()
    def encode(self, instructions):
        """Return zero-padded token features [B,L,D] and a boolean keep mask [B,L]."""
        if any(not isinstance(text, str) or not text.strip() for text in instructions):
            raise ValueError('Every LIBERO instruction must contain text')
        inputs = self.tokenizer(instructions, padding='max_length', max_length=self.max_tokens,
                                truncation=False, return_tensors=None)
        if any(len(ids) > self.max_tokens for ids in inputs['input_ids']):
            raise ValueError(f'An instruction exceeds model.language.max_tokens={self.max_tokens}')
        inputs = inputs.convert_to_tensors('pt')
        keep = inputs['attention_mask'].bool()
        features = self.encoder(**inputs).last_hidden_state.float()
        return features.masked_fill(~keep.unsqueeze(-1), 0), keep


class LanguageConditioner(nn.Module):
    """Use language to adjust visual queries and the global task token."""

    def __init__(self, language_dim, model_dim, attention_dim, num_heads):
        super().__init__()
        if attention_dim < 1 or num_heads < 1 or attention_dim % num_heads:
            raise ValueError('Language attention_dim must be a positive multiple of num_heads')
        self.num_heads = num_heads
        self.query = nn.Linear(model_dim, attention_dim, bias=False)
        self.key = nn.Linear(language_dim, attention_dim, bias=False)
        self.value = nn.Linear(language_dim, attention_dim, bias=False)
        self.query_update = nn.Linear(attention_dim, model_dim)
        self.sentence_norm = nn.LayerNorm(language_dim)
        self.task_update = nn.Linear(language_dim, model_dim)
        # Start with the original observation tokens when initializing from VTT weights.
        for layer in (self.query_update, self.task_update):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def visual_update(self, queries, features, keep):
        q = self.query(queries).unflatten(-1, (self.num_heads, -1)).transpose(1, 2)
        k = self.key(features).unflatten(-1, (self.num_heads, -1)).transpose(1, 2)
        v = self.value(features).unflatten(-1, (self.num_heads, -1)).transpose(1, 2)
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None, :])
        return self.query_update(context.transpose(1, 2).flatten(2))

    def global_update(self, features, keep):
        pooled = features.masked_fill(~keep.unsqueeze(-1), 0).sum(dim=1)
        pooled = pooled / keep.sum(dim=1, keepdim=True).clamp_min(1)
        return self.task_update(self.sentence_norm(pooled)).unsqueeze(1)
