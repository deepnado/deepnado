"""
Temporal models: tornado likelihood from several radar frames of one sample.

Implemented: the CNN + transformer (temporal.fusion "attention", AttentionFusion), the (2+1)D
convolution (temporal.fusion "conv3d", Conv3dFusion) and early fusion (temporal.fusion "early",
EarlyFusion: the frames stacked as input channels, the cheap multi-frame control). AttentionFusion
also runs on one frame (n_frames 1), as the control that has the transformer but no history. The
design, and the other arms planned beside them, are in docs/temporal_model/03-architectures.md.
"""

from typing import Any, Dict

import torch
from torch import nn

from deepnado.models.baseline import TornadoLikelihood, VggBlock, maxpool2d_same

CONV3D_BLOCKS = 2  # (2+1)D: blocks 1-2 keep the frame axis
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

    With n_frames 1 it is a control: the same transformer (self-attention over the latest frame's
    450 tokens only) and parameters, but no history. Its input may then be [batch, tilt, az, rng]
    (the loader drops the time axis for one frame).

    attention_identity_init (temporal.attention_identity_init) zeroes each transformer layer's
    output projections and drops the final LayerNorm, so the model starts as the baseline CNN on
    the latest frame and learns how much to add from the others. Off (the default, and t1-t6),
    the transformer's random updates swamp the CNN features from the first step.
    """

    def __init__(
        self,
        n_frames: int = 4,
        attention_layers: int = 2,
        attention_heads: int = 4,
        attention_dropout: float = 0.1,
        attention_identity_init: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if n_frames < 1:
            raise ValueError("AttentionFusion needs n_frames >= 1.")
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
            norm_first=True,  # pre-norm: each sublayer adds to the residual stream x
        )
        self.attention_identity_init = attention_identity_init
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=attention_layers,
            # The original model ends with a LayerNorm, so block 4 sees every token rescaled to
            # the same size. With identity init there is none: block 4 sees the residual stream.
            norm=None if attention_identity_init else nn.LayerNorm(width),
            enable_nested_tensor=False,  # not supported with norm_first; silences a warning
        )
        if attention_identity_init:
            # Zero each layer's last projections (attention out_proj, feed-forward linear2), so
            # every sublayer adds exactly 0 at the start and the transformer is the identity:
            # block 4 gets the last frame's block-3 features (plus its small time embedding), as
            # in the baseline. Without this, default-initialized layers add updates several
            # times larger than the CNN features they sit on, so block 4 starts from mostly
            # random input. Gradients still reach the zeroed weights, so the layers learn from
            # the first step how much to add from the other frames.
            for enc_layer in self.transformer.layers:
                for proj in (enc_layer.self_attn.out_proj, enc_layer.linear2):
                    nn.init.zeros_(proj.weight)
                    nn.init.zeros_(proj.bias)

    def forward(self, data: Dict[str, Any]):
        x = self.stack_inputs(data)  # [batch, time, channels, az, rng]
        if self.n_frames == 1 and x.dim() == 4:
            x = x.unsqueeze(1)  # one frame loaded without its time axis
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


class Conv3dFusion(TornadoLikelihood):
    """
    (2+1)D convolution. In blocks 1-2, each 3x3 CoordConv layer runs on every frame with shared
    weights (the frames folded into the batch), followed by a convolution across the frames only
    (kernel 3 in time, 1x1 in space, zero-padded so the frame count stays T) and a ReLU. So the
    frames exchange information at every layer of the first two blocks, at the same position.
    After block 2 the T feature maps are concatenated along channels and a 1x1 convolution
    (+ ReLU) merges them back to the baseline's width; blocks 3-4 and the head then run as in the
    baseline.

    Each temporal convolution starts as the identity (centre tap 1, the rest 0), so at
    initialization blocks 1-2 read each frame exactly as the baseline reads one, and training
    learns how much to mix the frames.

    Input and output as AttentionFusion: radar and mask on [batch, time, tilt, az, rng], one set
    of coordinates [batch, coords, az, rng], output a [batch, 1, h, w] likelihood map.
    """

    def __init__(self, n_frames: int = 4, **kwargs):
        super().__init__(**kwargs)
        if n_frames < 2:
            raise ValueError("Conv3dFusion needs n_frames >= 2; use TornadoLikelihood for 1.")
        self.n_frames = n_frames
        self.temporal_convs = nn.ModuleList()
        for blk in self.blocks[:CONV3D_BLOCKS]:
            convs = nn.ModuleList()
            for _ in blk.conv_block:
                width = blk.n_output_channels
                conv = nn.Conv3d(width, width, kernel_size=(3, 1, 1), padding=(1, 0, 0))
                with torch.no_grad():  # identity in time: out[c] = in[c] at the same frame
                    conv.weight.zero_()
                    conv.weight[:, :, 1, 0, 0] = torch.eye(width)
                    conv.bias.zero_()
                convs.append(conv)
            self.temporal_convs.append(convs)
        merged = self.blocks[CONV3D_BLOCKS - 1].n_output_channels
        self.merge_frames = nn.Sequential(
            nn.Conv2d(n_frames * merged, merged, kernel_size=1), nn.ReLU()
        )

    def _mix_frames(self, conv, x, b, t):
        """Temporal convolution of folded [batch*time, C, h, w] features, returned folded."""
        _, ch, h, w = x.shape
        x = x.reshape(b, t, ch, h, w).transpose(1, 2)  # [batch, C, time, h, w]
        x = torch.relu(conv(x))
        return x.transpose(1, 2).reshape(b * t, ch, h, w)

    def forward(self, data: Dict[str, Any]):
        x = self.stack_inputs(data)  # [batch, time, channels, az, rng]
        if x.dim() != 5 or x.shape[1] != self.n_frames:
            raise ValueError(
                f"Expected inputs on [batch, {self.n_frames}, tilt, az, rng], got radar channels "
                f"stacked to {tuple(x.shape)}. Load the data with n_frames={self.n_frames}."
            )
        b, t = x.shape[:2]
        c = data["coordinates"]
        c = c.unsqueeze(1).expand(b, t, *c.shape[1:]).reshape(b * t, *c.shape[1:])
        x = x.reshape(b * t, *x.shape[2:])
        for blk, convs in zip(self.blocks[:CONV3D_BLOCKS], self.temporal_convs):
            # VggBlock.forward, with a convolution across frames after each CoordConv layer.
            for layer, conv in zip(blk.conv_block, convs):
                x, c = layer((x, c))
                x = self._mix_frames(conv, x, b, t)
            x = maxpool2d_same(x, kernel_size=2, stride=2)
            c = maxpool2d_same(c, kernel_size=2, stride=2)
            if blk.drop:
                x = blk.drop(x)
        _, ch, h, w = x.shape
        x = self.merge_frames(x.reshape(b, t * ch, h, w))  # frames stacked on channels -> width
        c = c.reshape(b, t, *c.shape[1:])[:, -1]  # the same for every frame; keep one set
        return self.decode(x, c, from_block=CONV3D_BLOCKS + 1)


class EarlyFusion(TornadoLikelihood):
    """
    Early fusion: the frames stacked as input channels. The baseline CNN, except that block 1
    reads n_frames * 14 channels (oldest frame first) instead of 14; everything after its first
    convolution is the baseline. The cheapest way to give a CNN the history, and the control
    against which the transformer has to earn its cost. Default initialization (no identity
    start).

    Input and output as AttentionFusion: radar and mask on [batch, time, tilt, az, rng], one set
    of coordinates [batch, coords, az, rng], output a [batch, 1, h, w] likelihood map.
    """

    def __init__(self, n_frames: int = 4, **kwargs):
        super().__init__(**kwargs)
        if n_frames < 2:
            raise ValueError("EarlyFusion needs n_frames >= 2; use TornadoLikelihood for 1.")
        self.n_frames = n_frames
        blk = self.blk1
        self.blk1 = VggBlock(
            n_frames * blk.input_image_channels,
            blk.input_coordinate_channels,
            blk.n_output_channels,
            kernel_size=blk.kernel_size,
            n_convs=blk.n_convs,
            drop_rate=blk.drop_rate,
        )

    def forward(self, data: Dict[str, Any]):
        x = self.stack_inputs(data)  # [batch, time, channels, az, rng]
        if x.dim() != 5 or x.shape[1] != self.n_frames:
            raise ValueError(
                f"Expected inputs on [batch, {self.n_frames}, tilt, az, rng], got radar channels "
                f"stacked to {tuple(x.shape)}. Load the data with n_frames={self.n_frames}."
            )
        b, t, ch = x.shape[:3]
        x, c = self.encode(x.reshape(b, t * ch, *x.shape[3:]), data["coordinates"])
        return self.decode(x, c)
