"""
Temporal models: tornado likelihood from several radar frames of one sample.

Only the CNN + transformer arm (temporal.fusion "attention") is implemented. The design, and the
other arms planned beside it, are in docs/temporal_model/03-architectures.md.
"""

from typing import Any, Dict

import torch
from torch import nn

from deepnado.models.baseline import TornadoLikelihood

FUSION_BLOCK = 3  # attention runs on the block-3 feature maps (192 x 15 x 30 at 48 filters)


class AttentionFusion(TornadoLikelihood):
    """
    CNN + transformer. Blocks 1-3 of the baseline run on every frame with shared weights (the
    frames are folded into the batch). Each frame's block-3 feature map becomes h*w tokens of
    4*start_filters numbers; a learned time embedding marks which frame a token came from. A
    transformer encoder with full space-time attention lets every token attend to every token of
    every frame, so a feature in the last frame can find the same feature in an earlier frame at a
    different position (the storm moves). The last frame's tokens are folded back into a map and go
    through block 4 and the head, as in the baseline.

    Input: radar variables and range_folded_mask on [batch, time, tilt, az, rng] (time = n_frames,
    ending with the latest frame) and coordinates on [batch, coords, az, rng] (one set for all
    frames, since every frame covers the same patch). Output: a [batch, 1, h, w] likelihood map,
    like TornadoLikelihood, so the trainer's max pooling and metrics are unchanged.
    """

    def __init__(
        self,
        n_frames: int = 4,
        attention_layers: int = 2,
        attention_heads: int = 4,
        attention_dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if n_frames < 2:
            raise ValueError("AttentionFusion needs n_frames >= 2; use TornadoLikelihood for 1.")
        self.n_frames = n_frames
        width = 4 * self.start_filters  # channels out of block 3
        if width % attention_heads:
            raise ValueError(
                f"attention_heads ({attention_heads}) must divide the token width ({width})."
            )
        self.time_embedding = nn.Parameter(torch.zeros(n_frames, width))
        nn.init.trunc_normal_(self.time_embedding, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=attention_heads,
            dim_feedforward=4 * width,
            dropout=attention_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # pre-norm: the residual path stays the CNN features
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=attention_layers,
            norm=nn.LayerNorm(width),
            enable_nested_tensor=False,  # not supported with norm_first; silences a warning
        )

    def forward(self, data: Dict[str, Any]):
        x = self.stack_inputs(data)  # [batch, time, channels, az, rng]
        if x.dim() != 5 or x.shape[1] != self.n_frames:
            raise ValueError(
                f"Expected inputs on [batch, {self.n_frames}, tilt, az, rng], got radar channels "
                f"stacked to {tuple(x.shape)}. Load the data with n_frames={self.n_frames}."
            )
        b, t = x.shape[:2]
        c = data["coordinates"]  # [batch, coords, az, rng]
        # Fold the frames into the batch: the shared blocks read each frame like one sample.
        c_frames = c.unsqueeze(1).expand(b, t, *c.shape[1:]).reshape(b * t, *c.shape[1:])
        x, c = self.encode(x.reshape(b * t, *x.shape[2:]), c_frames, upto_block=FUSION_BLOCK)
        _, width, h, w = x.shape

        # [batch*time, width, h, w] -> [batch, time, h, w, width] -> tokens [batch, time*h*w, width]
        tokens = x.reshape(b, t, width, h, w).permute(0, 1, 3, 4, 2)
        tokens = tokens + self.time_embedding[None, :, None, None, :]
        tokens = self.transformer(tokens.reshape(b, t * h * w, width))

        # The last frame's tokens, now informed by every frame, back to [batch, width, h, w].
        x = tokens.reshape(b, t, h, w, width)[:, -1].permute(0, 3, 1, 2).contiguous()
        c = c.reshape(b, t, *c.shape[1:])[:, -1]  # the same for every frame; keep one set
        return self.decode(x, c, from_block=FUSION_BLOCK + 1)
