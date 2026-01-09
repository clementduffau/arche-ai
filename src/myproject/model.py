import copy
import math
from typing import Optional, Iterable

import enformer_pytorch
import torch
from borzoi_pytorch import Borzoi
from borzoi_pytorch.config_borzoi import BorzoiConfig
from borzoi_pytorch.pytorch_borzoi_transformer import FlashAttention
from borzoi_pytorch.pytorch_borzoi_utils import (
    Residual,
    TargetLengthCrop,
    undo_squashed_scale,
)
from einops import rearrange
from enformer_pytorch.finetune import HeadAdapterWrapper
from torch import einsum, nn
from transformers import PretrainedConfig, PreTrainedModel


# -----------------------------------------------------------------------------
# Convenience constructors / model loaders
# -----------------------------------------------------------------------------

def load_flashzoi_model_or():
    """
    Load a pretrained Borzoi/FlashZoi model from Hugging Face.

    Notes:
    - The repo name suggests multiple checkpoints exist: 'flashzoi-replicate-[0-3]'.
    - Returns a Borzoi model instance with pretrained weights.
    """
    model = Borzoi.from_pretrained("johahi/flashzoi-replicate-0")
    return model


def load_flashzoi_model_headadapter(dropout_rate, from_scratch, num_tracks):
    """
    Build a model that uses a pretrained FlashZoi backbone but replaces / adapts the head.

    Parameters
    ----------
    dropout_rate : float
        Dropout applied before the adapter head.
    from_scratch : bool
        (Currently unused in the config; likely intended to optionally skip loading pretrained weights.)
    num_tracks : int
        Number of output tracks (tasks) predicted by the replacement head.

    Returns
    -------
    FlashZoiReplaceHead
        HF-compatible model wrapper with frozen backbone (by default) and new head.
    """
    config = FlashZoiHeadAdapterConfig(
        num_tracks, dropout_rate, freeze_flashzoi=True
    )
    return FlashZoiReplaceHead(config)


def load_flashzoi_model(dropout_rate):
    """
    Build a Borzoi model from a fresh BorzoiConfig (not loading pretrained weights).

    Useful for training from scratch or debugging architecture changes.
    """
    flashzoi_config = BorzoiConfig(depth=8, head=8, dropout_rate=dropout_rate)
    return Borzoi(flashzoi_config)


def load_flashzoi_model_multitask(dropout_rate):
    """
    Build a multitask Borzoi model configured with separate human and mouse heads.

    This relies on BorzoiConfig flags enable_human_head / enable_mouse_head.
    """
    flashzoi_config = BorzoiConfig(
        depth=8,
        head=8,
        dropout_rate=dropout_rate,
        enable_human_head=True,
        enable_mouse_head=True,
    )
    return Borzoi(flashzoi_config)


# -----------------------------------------------------------------------------
# Hugging Face config for a "backbone + adapter head" setup
# -----------------------------------------------------------------------------

class FlashZoiHeadAdapterConfig(PretrainedConfig):
    """
    Hugging Face configuration object for the FlashZoi model with a replaced/adapter head.

    Storing configuration in a PretrainedConfig allows:
    - save_pretrained / from_pretrained workflows,
    - clean reproducibility of model architecture and training choices.
    """
    model_type = "flashzoi_head_adapter"

    def __init__(
        self,
        num_tracks: int = 1,
        dropout_rate: float = 0.0,
        freeze_flashzoi: bool = True,
        finetune_last_n_layers_only: Optional[int] = None,
        loss_kind: str = "poisson",
        pretrained_model_name: str = "johahi/flashzoi-replicate-0",
        flashzoi_config=BorzoiConfig(),
        **kwargs,
    ):
        super().__init__(**kwargs)

        # How many output channels (tracks) the adapter head should produce
        self.num_tracks = num_tracks

        # Dropout applied before the adapter head
        self.dropout_rate = dropout_rate

        # Whether to freeze backbone weights (train only the new head)
        self.freeze_flashzoi = freeze_flashzoi

        # Optional: only finetune the last N layers (not implemented in the wrapper below yet)
        self.finetune_last_n_layers_only = finetune_last_n_layers_only

        # A string label for the loss kind (useful for training scripts)
        self.loss_kind = loss_kind

        # HF repo id / name for the pretrained backbone
        self.pretrained_model_name = pretrained_model_name

        # Store BorzoiConfig in a serializable way
        self.flashzoi_config = flashzoi_config

        # Ensure flashzoi_config becomes a dict so it can be serialized in config.json
        if flashzoi_config is None:
            self.flashzoi_config = {}
        elif hasattr(flashzoi_config, "to_dict"):
            self.flashzoi_config = flashzoi_config.to_dict()
        elif isinstance(flashzoi_config, dict):
            self.flashzoi_config = flashzoi_config
        else:
            # Fallback for dataclasses or other config-like objects
            try:
                from dataclasses import asdict
                self.flashzoi_config = asdict(flashzoi_config)
            except Exception:
                self.flashzoi_config = {}

    def to_dict(self):
        """
        Extend the default HF serialization to include our custom fields.
        """
        d = super().to_dict()
        d.update({
            "num_tracks": self.num_tracks,
            "dropout_rate": self.dropout_rate,
            "freeze_flashzoi": self.freeze_flashzoi,
            "loss_kind": self.loss_kind,
            "pretrained_model_name": self.pretrained_model_name,
            "flashzoi_config": self.flashzoi_config,
        })
        return d


# -----------------------------------------------------------------------------
# HF PreTrainedModel wrapper that loads Borzoi backbone and replaces the output head
# -----------------------------------------------------------------------------

class FlashZoiReplaceHead(PreTrainedModel):
    """
    Hugging Face compatible model that:
    - loads a pretrained Borzoi/FlashZoi backbone,
    - optionally freezes it,
    - attaches a custom 1D-conv adapter head to produce num_tracks outputs.

    Output shape:
    - forward returns shape (B, L, num_tracks) after permuting back from Conv1d format.
    """
    config_class = FlashZoiHeadAdapterConfig

    def __init__(self, config: FlashZoiHeadAdapterConfig):
        super().__init__(config)
        self.config = config

        # Load the Borzoi config from the same pretrained repo
        # (This defines architecture parameters like depth/heads/etc.)
        borzoi_cfg = BorzoiConfig.from_pretrained(config.pretrained_model_name)

        # Instantiate the Borzoi backbone and load pretrained weights
        self.borzoi = Borzoi(borzoi_cfg)

        # Hidden dimensionality expected at the adapter input.
        # Here hard-coded to 1920 (must match backbone output channels).
        self.hidden_dim = 1920

        # Normalization and dropout before adapter head
        self.head_norms = nn.LayerNorm(1920)
        self.dropout = nn.Dropout(p=config.dropout_rate)

        # Adapter head: a small Conv1d MLP-like stack ending with Softplus
        # Softplus ensures non-negative outputs, convenient for count regression losses.
        layers = [
            nn.Conv1d(1920, 512, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(512, 256, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(256, config.num_tracks, kernel_size=1),
            nn.Softplus()
        ]
        self.adapter = nn.Sequential(*layers)

        # Freeze backbone parameters if requested (train only the adapter head)
        if config.freeze_flashzoi:
            for p in self.borzoi.parameters():
                p.requires_grad = False

    def forward(self, input_oh: torch.Tensor):
        """
        Forward pass.

        Parameters
        ----------
        input_oh : torch.Tensor
            One-hot encoded input sequence, shape depends on Borzoi implementation
            (commonly (B, 4, L) or similar).

        Returns
        -------
        torch.Tensor
            Predictions with shape (B, L_out, num_tracks).
        """
        # Get embeddings after the model's target-length cropping step
        embs = self.borzoi.get_embs_after_crop(input_oh)

        # Apply Borzoi's final convolutional blocks that join/merge features
        embs = self.borzoi.final_joined_convs(embs)

        # Regularization
        embs = self.dropout(embs)

        # LayerNorm expects last dimension = channels, so permute to (B, L, C),
        # normalize, then permute back to Conv1d format (B, C, L).
        embs = self.head_norms(embs.permute(0, 2, 1)).permute(0, 2, 1)

        # Adapter head operates on Conv1d format (B, C, L)
        out = self.adapter(embs)

        # Convert back to (B, L, tracks)
        out = out.permute(0, 2, 1).contiguous()

        return out


# -----------------------------------------------------------------------------
# Helper for building heads and a multi-resolution adapter module
# -----------------------------------------------------------------------------

def make_head(num_tracks, in_ch):
    """
    Build a small Conv1d "MLP" head that maps in_ch -> num_tracks using 1x1 convolutions.

    Ends with Softplus to ensure non-negative outputs.
    Expects input shape (B, in_ch, L) and returns (B, num_tracks, L).
    """
    return nn.Sequential(
        nn.Conv1d(in_ch, 512, kernel_size=1),
        nn.GELU(),
        nn.Conv1d(512, 256, kernel_size=1),
        nn.GELU(),
        nn.Conv1d(256, num_tracks, kernel_size=1),
        nn.Softplus(),
    )


class MultiHeadAdapter(nn.Module):
    """
    Adapter that produces multiple outputs from the same embeddings.

    Intended use:
    - Generate predictions at different effective resolutions (e.g. raw / 1kb / 10kb),
      even though in this snippet each head currently has the same architecture and
      returns the same length. (Any resolution change would need pooling/striding.)

    Returns a dict of tensors, each shaped (B, L, num_tracks).
    """
    def __init__(self, in_ch: int, num_tracks: int, dropout: float):
        super().__init__()

        # Normalize over channels; need (B, L, C) for LayerNorm
        self.norm = nn.LayerNorm(in_ch)
        self.drop = nn.Dropout(p=dropout)

        # Three independent heads
        self.head_raw = make_head(num_tracks, in_ch)
        self.head_1kb = make_head(num_tracks, in_ch)
        self.head_10kb = make_head(num_tracks, in_ch)

    def forward(self, embs: torch.Tensor):
        """
        Parameters
        ----------
        embs : torch.Tensor
            Backbone embeddings, expected shape (B, C, L)

        Returns
        -------
        dict
            {
              "raw":  (B, L, num_tracks),
              "1kb":  (B, L, num_tracks),
              "10kb": (B, L, num_tracks),
            }
        """
        # Apply dropout to embeddings
        x = self.drop(embs)

        # LayerNorm in (B, L, C) space then permute back
        x = self.norm(x.permute(0, 2, 1)).permute(0, 2, 1)

        # Run each head: outputs are (B, tracks, L)
        out_raw = self.head_raw(x)
        out_1kb = self.head_1kb(x)
        out_10kb = self.head_10kb(x)

        # Return in (B, L, tracks) format for convenience
        return {
            "raw":  out_raw.permute(0, 2, 1).contiguous(),
            "1kb":  out_1kb.permute(0, 2, 1).contiguous(),
            "10kb": out_10kb.permute(0, 2, 1).contiguous(),
        }
