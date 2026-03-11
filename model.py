"""
model.py — LaneNet Architecture (Fixed + Seg-Guided)
======================================================
All components are driven by ModelConfig. No hardcoded dataset values.

Bug fixes applied (tagged inline):
  [BUG-1]  coarse.detach() missing before refine head — gradients corrupted coarse head
  [BUG-2]  ExistenceHead num_lanes default=6 inconsistent with LaneNet max_lanes=5
  [BUG-3]  StripProposalHead output [B,S,H,W] — semantically wrong, now [B,S,W]
  [BUG-4]  ConvStem + ShallowCNNStage defined but never instantiated — removed
  [BUG-5]  StripProposalHead always instantiated/run even when disabled — now gated

Architectural fixes applied (tagged inline):
  [ARCH-1]  Two separate RESA+ modules — replaced with one shared RESA on p2
  [ARCH-2]  BezierCoarseHead O(n²) cross-attention over H×W tokens — replaced with
            strip-pool → MLP which is O(L×K) and far more stable
  [ARCH-3]  ExistenceHead global pool destroys spatial info — now column-strip pooling
  [ARCH-4]  RESA directions hardcoded 4-way — now driven by cfg.resa_directions
  [ARCH-5]  All hyperparams (num_ctrl, max_lanes, backbone) scattered — all from cfg
  [ARCH-6]  FPN backbone channels hardcoded for B0 — now from cfg.backbone_channels
  [ARCH-7]  inplace=True restored (False was overly conservative, wastes 20% memory)

Improvements added (tagged [IMP-*]):
  [IMP-1]  BezierCoarseHead now predicts BOTH (x, y) instead of fixed y-coords.
           Fixed y was a good prior but prevented the head from adapting to sloped
           or perspective-distorted lane layouts. Both coords predicted via Sigmoid.
  [IMP-2]  Segmentation-guided feature fusion (CLRNet/SCNN-style):
           seg_head runs BEFORE Bezier heads. Its output is downsampled and
           concatenated with p3_like, then fused via a 1×1 conv.
           Effect: Bezier heads receive lane-amplified features — background noise
           is suppressed, regression problem becomes much easier.
           Topology:  p2_resa → seg_head → seg_small
                      [p3_like || seg_small] → seg_fusion → p3_guided
  [IMP-3]  LayerNorm applied to p3_guided before both Bezier heads.
           Stabilises the input distribution to the regressors, especially
           important early in training before BN statistics have warmed up.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerModel

from config import ModelConfig, BACKBONE_REGISTRY


# ═══════════════════════════════════════════════════════════════════════════════
# Shared Building Block
# ═══════════════════════════════════════════════════════════════════════════════

class ConvBNReLU(nn.Module):
    """Standard Conv2d → BatchNorm2d → ReLU block."""
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, s, p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),   # [ARCH-7] Restored inplace=True (safe here, saves memory)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ═══════════════════════════════════════════════════════════════════════════════
# FPN Neck
# ═══════════════════════════════════════════════════════════════════════════════

class FPNNeck(nn.Module):
    """
    Lightweight Feature Pyramid Network over C2, C3, C4 from MiT backbone.
    [ARCH-6] in_dims sourced from cfg.backbone_channels — backbone-agnostic.

    C1 (stride 4) deliberately omitted: too noisy / low-level for lane detection.
    Output: p2 (stride 8), p3 (stride 16), p4 (stride 32) — all at out_ch channels.
    """
    def __init__(self, in_dims: list, out_ch: int):
        super().__init__()
        # 1×1 lateral projections to align channel counts
        self.lateral = nn.ModuleList([nn.Conv2d(d, out_ch, 1) for d in in_dims])
        # 3×3 smooth convs after top-down addition (suppress aliasing)
        self.smooth  = nn.ModuleList([ConvBNReLU(out_ch, out_ch) for _ in in_dims])

    def forward(self, c2: torch.Tensor, c3: torch.Tensor, c4: torch.Tensor):
        # Top-down pathway: start from deepest feature
        p4 = self.lateral[2](c4)
        p3 = self.lateral[1](c3) + F.interpolate(p4, size=c3.shape[-2:],
                                                   mode='bilinear', align_corners=False)
        p2 = self.lateral[0](c2) + F.interpolate(p3, size=c2.shape[-2:],
                                                   mode='bilinear', align_corners=False)
        p4 = self.smooth[2](p4)
        p3 = self.smooth[1](p3)
        p2 = self.smooth[0](p2)
        return p2, p3, p4   # strides: /8, /16, /32


# ═══════════════════════════════════════════════════════════════════════════════
# MiT Backbone Wrapper
# ═══════════════════════════════════════════════════════════════════════════════

class MiTBackbone(nn.Module):
    """
    Wraps HuggingFace SegformerModel and attaches FPN neck.
    [ARCH-5][ARCH-6] Backbone variant and FPN channels driven entirely by cfg.
    """
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.mit = SegformerModel.from_pretrained(cfg.backbone_hf_id)
        self.fpn = FPNNeck(in_dims=cfg.backbone_channels, out_ch=cfg.fpn_out_ch)

    def forward(self, x: torch.Tensor):
        """
        x: [B, 3, H, W]  normalized with ImageNet mean/std
        Returns: p2 [B,C,H/8,W/8], p3 [B,C,H/16,W/16], p4 [B,C,H/32,W/32]

        MiT hidden_states layout:
          [0] = C1  stride /4   (dropped — too low-level)
          [1] = C2  stride /8
          [2] = C3  stride /16
          [3] = C4  stride /32
        """
        hs = self.mit(x, output_hidden_states=True).hidden_states
        return self.fpn(hs[1], hs[2], hs[3])


# ═══════════════════════════════════════════════════════════════════════════════
# RESA+ — Recurrent Feature Shift Aggregator
# ═══════════════════════════════════════════════════════════════════════════════

class RESAPlus(nn.Module):
    """
    Directional recurrent feature propagation for long-range spatial context.

    [ARCH-4] Directions are now a config parameter:
      TUSimple  → ["up","down"]              (vertical-dominant lanes)
      CULane    → ["up","down","left","right"] (curved + horizontal context)

    [ARCH-1] Only ONE instance is created in LaneNet (was 2 — doubled cost).
             Applied on p2 (stride /8). Bezier heads use avg_pool(p2_resa) instead.

    Architecture per iteration:
      For each active direction d:
        msg_d  = depthwise_1D_conv_d(feat)
      agg    = mean(all msg_d)
      gate   = sigmoid(1×1_conv(feat))
      feat   = feat + alpha * gate * agg
      feat   = ReLU(BN(feat))
    """
    def __init__(self, ch: int, iter_steps: int, kernel_size: int,
                 alpha: float, directions: list):
        super().__init__()
        self.iter_steps = iter_steps
        self.alpha      = alpha
        self.directions = directions

        # Only build convs for the requested directions
        self.dir_convs = nn.ModuleDict()
        for d in directions:
            if d in ("up", "down"):
                conv = nn.Conv2d(ch, ch, kernel_size=(kernel_size, 1),
                                 padding=(kernel_size // 2, 0), groups=ch, bias=False)
            else:  # left / right
                conv = nn.Conv2d(ch, ch, kernel_size=(1, kernel_size),
                                 padding=(0, kernel_size // 2), groups=ch, bias=False)
            self.dir_convs[d] = conv

        self.gate = nn.Sequential(
            nn.Conv2d(ch, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
            nn.Sigmoid(),
        )
        self.norm = nn.BatchNorm2d(ch)
        self.act  = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = x
        n    = len(self.directions)
        for _ in range(self.iter_steps):
            msgs = [self.dir_convs[d](feat) for d in self.directions]
            agg  = sum(msgs) / n                   # mean across directions
            gate = self.gate(feat)
            feat = feat + self.alpha * gate * agg
            feat = self.act(self.norm(feat))
        return feat


# ═══════════════════════════════════════════════════════════════════════════════
# 2D Sinusoidal Positional Encoding
# ═══════════════════════════════════════════════════════════════════════════════

class PositionalEncoding2D(nn.Module):
    """
    Sinusoidal 2D positional encoding added to a spatial feature map.
    Even channels encode x-position, odd channels encode y-position.
    Requires channels to be even.
    """
    def __init__(self, channels: int):
        super().__init__()
        assert channels % 2 == 0, f"channels must be even, got {channels}"
        self.channels = channels

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        B, C, H, W = feat.shape
        half = C // 2

        div = torch.exp(
            torch.arange(0, half, device=feat.device).float()
            * -(torch.log(torch.tensor(10000.0)) / half)
        )  # [half]

        x_pos = torch.arange(W, device=feat.device).float() / W  # [W]
        y_pos = torch.arange(H, device=feat.device).float() / H  # [H]

        # [half, W] and [half, H]
        enc_x = torch.sin(x_pos.unsqueeze(0) * div.unsqueeze(1))
        enc_y = torch.sin(y_pos.unsqueeze(0) * div.unsqueeze(1))

        pe = torch.zeros(C, H, W, device=feat.device)
        # Broadcast: enc_x over H, enc_y over W
        pe[0::2] = enc_x.unsqueeze(1).expand(-1, H, -1)   # [half, H, W]
        pe[1::2] = enc_y.unsqueeze(2).expand(-1, -1, W)   # [half, H, W]

        return feat + pe.unsqueeze(0)   # broadcast over batch


# ═══════════════════════════════════════════════════════════════════════════════
# Bezier Coarse Head
# ═══════════════════════════════════════════════════════════════════════════════

class BezierCoarseHead(nn.Module):
    """
    Predicts initial Bezier control points for each lane slot.

    [ARCH-2] REPLACED: DETR-style cross-attention over H×W tokens (O(n²)) with
    Strip-Pool MLP (O(L × K)):
      1. Pool spatial feature to [num_ctrl × max_lanes] grid via AdaptiveAvgPool2d
      2. Per-(lane, ctrl_pt) MLP predicts (x, y) control point coordinates

    [IMP-1] NOW PREDICTS BOTH (x, y):
      Previously y was fixed as uniform linspace(0,1,K). This prevented the head
      from adapting to real perspective geometry where lane points are NOT uniformly
      distributed vertically (they cluster near the horizon). Predicting y via a
      separate Sigmoid head adds only K extra outputs per lane but allows the model
      to learn the true vertical distribution from data.

      Both x and y are predicted independently:
        x_head: in_ch → 128 → 1 (Sigmoid) — horizontal position
        y_head: in_ch → 64  → 1 (Sigmoid) — vertical position

      Separate heads keep the two coordinates decoupled — important because
      x is far harder to predict than y (perspective foreshortening).
    """
    def __init__(self, in_ch: int, num_ctrl: int, max_lanes: int):
        super().__init__()
        self.num_ctrl  = num_ctrl
        self.max_lanes = max_lanes

        self.pos_enc = PositionalEncoding2D(in_ch)

        # Pool to exactly (num_ctrl rows × max_lanes cols) → one feature vec per slot
        self.pool = nn.AdaptiveAvgPool2d((num_ctrl, max_lanes))

        # [IMP-1] Separate heads for x and y — decoupled regression
        # x: hard (horizontal lane position under perspective)
        self.x_head = nn.Sequential(
            nn.Linear(in_ch, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid(),   # x ∈ [0, 1]
        )
        # y: easier (vertical distribution), lighter head
        self.y_head = nn.Sequential(
            nn.Linear(in_ch, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid(),   # y ∈ [0, 1]
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """
        feat: [B, C, H, W]  ← already seg-guided and LayerNorm'd by LaneNet.forward()
        Returns: ctrl_pts [B, max_lanes, num_ctrl, 2]  (x,y normalized to [0,1])
        """
        feat   = self.pos_enc(feat)                        # [B, C, H, W]
        pooled = self.pool(feat)                           # [B, C, num_ctrl, max_lanes]
        pooled = pooled.permute(0, 3, 2, 1)               # [B, max_lanes, num_ctrl, C]

        x_pred = self.x_head(pooled).squeeze(-1)           # [B, max_lanes, num_ctrl]
        y_pred = self.y_head(pooled).squeeze(-1)           # [B, max_lanes, num_ctrl]

        ctrl_pts = torch.stack([x_pred, y_pred], dim=-1)  # [B, max_lanes, num_ctrl, 2]
        return ctrl_pts


# ═══════════════════════════════════════════════════════════════════════════════
# Bezier Refine Head
# ═══════════════════════════════════════════════════════════════════════════════

class BezierRefineHead(nn.Module):
    """
    Refines coarse control points by sampling features at their locations.

    [BUG-1] FIX: Caller MUST pass coarse_pts.detach(). Explicit at call site.

    [IMP-1] NOW REFINES BOTH (x, y):
      Since CoarseHead now predicts both coords, RefineHead must also output Δy.
      delta_head now outputs num_ctrl*2 values (Δx, Δy per control point).
      Both deltas are scaled by delta_scale = 0.05 (±5% of image dimension).

    Design:
      - grid_sample features at coarse control point locations
      - Point-wise MLP compresses sampled features
      - Lane-wise MLP predicts (Δx, Δy) per control point
      - Final: refined = clamp(coarse + delta, 0, 1)
    """
    def __init__(self, in_ch: int, num_ctrl: int, max_lanes: int):
        super().__init__()
        self.num_ctrl    = num_ctrl
        self.max_lanes   = max_lanes
        self.delta_scale = 0.05   # max refinement = ±5% of image size

        self.point_mlp = nn.Sequential(
            nn.Linear(in_ch, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )

        # [IMP-1] Output num_ctrl*2: Δx and Δy for every control point
        self.delta_head = nn.Sequential(
            nn.Linear(128 * num_ctrl, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_ctrl * 2),   # Δx + Δy per control point
            nn.Tanh(),                       # output ∈ [-1, 1], scaled below
        )

    def forward(self, feat: torch.Tensor, coarse_pts_detached: torch.Tensor) -> torch.Tensor:
        """
        feat:                [B, C, H, W]
        coarse_pts_detached: [B, max_lanes, num_ctrl, 2]  ← MUST be .detach()-ed by caller
        Returns: refined     [B, max_lanes, num_ctrl, 2]
        """
        B, C, H, W = feat.shape
        L, K = self.max_lanes, self.num_ctrl

        grid      = coarse_pts_detached * 2.0 - 1.0          # [0,1] → [-1,1]
        grid_flat = grid.view(B * L, K, 1, 2)

        feat_exp = feat.unsqueeze(1).expand(-1, L, -1, -1, -1).reshape(B * L, C, H, W)

        sampled = F.grid_sample(feat_exp, grid_flat,
                                mode='bilinear', padding_mode='border',
                                align_corners=True).squeeze(-1)   # [B*L, C, K]

        sampled     = sampled.view(B, L, C, K).permute(0, 1, 3, 2)  # [B, L, K, C]
        point_feats = self.point_mlp(sampled)                         # [B, L, K, 128]

        # [IMP-1] delta now covers both x and y
        delta = self.delta_head(point_feats.flatten(2))               # [B, L, K*2]
        delta = delta.view(B, L, K, 2) * self.delta_scale            # [B, L, K, 2]

        return torch.clamp(coarse_pts_detached + delta, 0.0, 1.0)


# ═══════════════════════════════════════════════════════════════════════════════
# Lane Existence Head
# ═══════════════════════════════════════════════════════════════════════════════

class ExistenceHead(nn.Module):
    """
    Per-lane binary existence classifier.

    [BUG-2]  FIX: num_lanes now always comes from cfg.max_lanes. Default of 6
             in the original code caused shape mismatch with max_lanes=5.

    [ARCH-3] FIX: Replaced blind global avg+max pool (destroys all spatial info,
             cannot distinguish left vs right lane) with:

    Column-Strip Pooling:
      1. Pool H → 1 via mean:          [B, C, H, W] → [B, C, W]
      2. Adaptive avg-pool W → L:      [B, C, W]    → [B, C, max_lanes]
      3. Per-strip MLP → scalar logit: [B, max_lanes, C] → [B, max_lanes]

    Each lane slot now has access to its own horizontal column of the image,
    allowing the model to learn left/right lane presence independently.
    """
    def __init__(self, in_ch: int, max_lanes: int):
        super().__init__()
        self.max_lanes = max_lanes

        self.strip_fc = nn.Sequential(
            nn.Linear(in_ch, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),   # one existence logit per lane strip
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """
        feat:    [B, C, H, W]
        Returns: [B, max_lanes]  raw logits (apply sigmoid for probability)
        """
        col  = feat.mean(dim=2)                            # [B, C, W]  pool height
        pool = F.adaptive_avg_pool1d(col, self.max_lanes)  # [B, C, max_lanes]
        pool = pool.permute(0, 2, 1)                       # [B, max_lanes, C]
        return self.strip_fc(pool).squeeze(-1)             # [B, max_lanes]


# ═══════════════════════════════════════════════════════════════════════════════
# Auxiliary Segmentation Head
# ═══════════════════════════════════════════════════════════════════════════════

class SegmentationHead(nn.Module):
    """
    Progressive 8× upsampling segmentation head with learned transposed convolutions.
    Input is p2 (stride /8) → output is full image resolution.

    Progressive channel reduction: in_ch → 64 → 32 → 16 → 1
    Each stage: Conv3×3 + BN + ReLU + ConvTranspose2d (2×)
    Final: 1×1 conv → Sigmoid (binary lane mask)

    Why learned upsampling (not bilinear)?
      Bilinear can produce blurry lane boundaries. ConvTranspose2d learns
      the upsampling kernel, producing sharper predictions.
    """
    def __init__(self, in_ch: int):
        super().__init__()
        self.up1 = nn.Sequential(
            ConvBNReLU(in_ch, 64),
            nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1),
        )
        self.up2 = nn.Sequential(
            ConvBNReLU(64, 32),
            nn.ConvTranspose2d(32, 32, kernel_size=4, stride=2, padding=1),
        )
        self.up3 = nn.Sequential(
            ConvBNReLU(32, 16),
            nn.ConvTranspose2d(16, 16, kernel_size=4, stride=2, padding=1),
        )
        self.final = nn.Conv2d(16, 1, 1)

    def forward(self, x: torch.Tensor, target_size: tuple) -> torch.Tensor:
        x = self.up1(x)   # /8  → /4
        x = self.up2(x)   # /4  → /2
        x = self.up3(x)   # /2  → /1
        x = self.final(x)
        # Minimal bilinear resize only if transposed convs produce off-by-1 size
        if x.shape[-2:] != target_size:
            x = F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)
        return torch.sigmoid(x)   # [B, 1, H, W] ∈ [0, 1]


# ═══════════════════════════════════════════════════════════════════════════════
# Strip Proposal Head  (optional — CULane / OpenLane)
# ═══════════════════════════════════════════════════════════════════════════════

class StripProposalHead(nn.Module):
    """
    Predicts per-strip lane confidence and optional x-offset.

    [BUG-3] FIX: Original output [B, S, H, W] is semantically wrong.
    Strips are 1D horizontal bands — there is no meaningful per-pixel prediction
    within a strip's height. Fixed: row-pool via mean(dim=2) → [B, S, W].

    Output:
      conf:   [B, num_strips, W]  — P(lane present) at each x-position per strip
      offset: [B, num_strips, W]  — optional sub-pixel y-offset per strip
    """
    def __init__(self, in_ch: int, num_strips: int, use_offset: bool):
        super().__init__()
        self.conv = nn.Sequential(
            ConvBNReLU(in_ch, 64),
            ConvBNReLU(64, 64),
        )
        self.conf_head   = nn.Conv2d(64, num_strips, 1)
        self.offset_head = nn.Conv2d(64, num_strips, 1) if use_offset else None

    def forward(self, feat: torch.Tensor) -> dict:
        f    = self.conv(feat)
        conf = self.conf_head(f).mean(dim=2)                              # [B, S, W]
        offset = self.offset_head(f).mean(dim=2) if self.offset_head else None
        return {"conf": conf, "offset": offset}


# ═══════════════════════════════════════════════════════════════════════════════
# LaneNet — Master Model
# ═══════════════════════════════════════════════════════════════════════════════

class LaneNet(nn.Module):
    """
    Config-driven lane detection model.

    Switching datasets requires only changing the config preset:
        model = LaneNet(ModelConfig.tusimple())
        model = LaneNet(ModelConfig.culane())
        model = LaneNet(ModelConfig.openlane())

    Forward output keys (only present if corresponding head is enabled):
        bezier_coarse:  [B, max_lanes, num_ctrl, 2]   always present
        bezier_refine:  [B, max_lanes, num_ctrl, 2]   if use_coarse_refine=True
        exist_logits:   [B, max_lanes]                always present
        segmentation:   [B, 1, H, W]                  if use_seg_aux=True
        proposals:      dict{conf, offset}            if use_strip_proposals=True
    """

    def __init__(self, cfg: ModelConfig):
        cfg.validate()
        super().__init__()
        self.cfg = cfg

        K  = cfg.num_ctrl_pts
        L  = cfg.max_lanes
        CH = cfg.fpn_out_ch

        # ── Encoder ──────────────────────────────────────────────────────────
        self.backbone = MiTBackbone(cfg)

        # ── Spatial Aggregator ───────────────────────────────────────────────
        # [ARCH-1] Single shared RESA on p2. Bezier heads use avg_pool(p2_resa).
        # Original had two separate RESA modules (one per task = doubled params+FLOPs)
        self.resa = RESAPlus(
            ch=CH,
            iter_steps=cfg.resa_iter,
            kernel_size=cfg.resa_kernel,
            alpha=cfg.resa_alpha,
            directions=cfg.resa_directions,  # [ARCH-4] direction-aware
        )

        # ── Task Heads ────────────────────────────────────────────────────────
        # Bezier Coarse: [ARCH-2] strip-pool MLP replaces O(n²) attention
        self.coarse_head = BezierCoarseHead(in_ch=CH, num_ctrl=K, max_lanes=L)

        # Bezier Refine: optional, only built when config says so
        self.refine_head = BezierRefineHead(in_ch=CH, num_ctrl=K, max_lanes=L) \
                           if cfg.use_coarse_refine else None

        # Existence: [BUG-2] num_lanes always == cfg.max_lanes, [ARCH-3] column-strip pool
        self.exist_head = ExistenceHead(in_ch=CH, max_lanes=L)

        # Seg aux: [BUG-5] only instantiated when enabled
        self.seg_head = SegmentationHead(in_ch=CH) if cfg.use_seg_aux else None

        # [IMP-2] Segmentation-guided feature fusion
        # When seg_head is enabled, its output is concatenated with p3_like then
        # fused back to CH channels via a 1×1 conv (no extra parameters otherwise).
        # Input channels: CH (features) + 1 (seg probability map) = CH+1
        self.seg_fusion = nn.Conv2d(CH + 1, CH, kernel_size=1, bias=False) \
                          if cfg.use_seg_aux else None

        # [IMP-3] LayerNorm before Bezier heads
        # Normalises the guided feature map's spatial distribution before regression.
        # Applied on the full [C, H, W] volume — stabilises early training when
        # BatchNorm statistics haven't converged yet.
        # NOTE: LayerNorm on 3D tensors normalises over [C, H, W] jointly, which
        # is exactly what we want here (full feature volume per sample).
        p3_H = cfg.input_size[0] // 16   # H at p3-equivalent scale
        p3_W = cfg.input_size[1] // 16
        self.feat_norm = nn.LayerNorm([CH, p3_H, p3_W])

        # Strip proposals: [BUG-5] only instantiated when enabled
        self.strip_head = StripProposalHead(
            in_ch=CH,
            num_strips=cfg.num_strips,
            use_offset=cfg.strip_use_offset,
        ) if cfg.use_strip_proposals else None

        self._init_weights()

    def _init_weights(self):
        """
        Xavier uniform init for all non-pretrained conv and linear layers.
        Pretrained MiT layers are identified by name prefix and skipped.
        """
        for name, m in self.named_modules():
            if "backbone.mit" in name:
                continue   # skip pretrained transformer weights
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> dict:
        """
        x: [B, 3, H, W]  normalized with ImageNet mean/std:
           mean=[0.485, 0.456, 0.406]   std=[0.229, 0.224, 0.225]

        Forward pass topology:
          x → backbone → p2, p3, p4
          p2 → RESA+ → p2_resa
          p2_resa → avg_pool → p3_like          (baseline features for Bezier)

          [IMP-2] Seg-guided path (when use_seg_aux=True):
            p2_resa → seg_head  → seg_map       (full-res lane probability)
            seg_map → interpolate → seg_small   (downsampled to p3 scale)
            cat([p3_like, seg_small]) → seg_fusion → p3_guided

          [IMP-3] LayerNorm:
            p3_guided → feat_norm → p3_norm     (stabilised for regression)

          p3_norm → coarse_head → bezier_coarse
          p3_norm + coarse.detach() → refine_head → bezier_refine
          p3_norm → exist_head → exist_logits
        """
        input_size = x.shape[-2:]   # (H, W) for seg head upsample target

        # ── Feature Extraction ────────────────────────────────────────────────
        p2, p3, p4 = self.backbone(x)    # p2:/8  p3:/16  p4:/32

        # ── Shared RESA+ on p2 (highest resolution) ───────────────────────────
        p2_resa = self.resa(p2)                                        # [B, CH, H/8, W/8]

        # Downscale for Bezier/Existence heads
        p3_like = F.avg_pool2d(p2_resa, kernel_size=2, stride=2)      # [B, CH, H/16, W/16]

        out = {}

        # ── [IMP-2] Segmentation-guided feature fusion ────────────────────────
        # Run seg head FIRST so its output can guide the Bezier heads.
        # This is the key insight from CLRNet/SCNN: the network already knows
        # where lanes are (segmentation is easy) — use that knowledge to focus
        # the harder Bezier regression on lane pixels only.
        if self.seg_head is not None:
            seg_map = self.seg_head(p2_resa, input_size)               # [B, 1, H, W]
            out['segmentation'] = seg_map

            # Downsample seg probability to p3 spatial scale
            seg_small = F.interpolate(seg_map.detach(),                # detach: seg loss
                                      size=p3_like.shape[-2:],         #  already computed
                                      mode='bilinear', align_corners=False)  # [B,1,H/16,W/16]

            # Concatenate and fuse: [B, CH+1, H/16, W/16] → [B, CH, H/16, W/16]
            # The 1×1 fusion conv learns how much weight to give the seg channel
            p3_guided = self.seg_fusion(torch.cat([p3_like, seg_small], dim=1))
        else:
            p3_guided = p3_like

        # ── [IMP-3] LayerNorm before Bezier heads ─────────────────────────────
        # Normalises feature distribution so Sigmoid regressors start from a
        # stable input range, regardless of how far training has progressed.
        p3_norm = self.feat_norm(p3_guided)                            # [B, CH, H/16, W/16]

        # ── Bezier Coarse (predicts both x and y) ─────────────────────────────
        coarse = self.coarse_head(p3_norm)                             # [B, L, K, 2]
        out['bezier_coarse'] = coarse

        # ── Bezier Refine (refines both Δx and Δy) ───────────────────────────
        # [BUG-1] coarse.detach() prevents refine gradients from corrupting coarse
        if self.refine_head is not None:
            out['bezier_refine'] = self.refine_head(p3_norm, coarse.detach())

        # ── Lane Existence ────────────────────────────────────────────────────
        # Also uses guided, normalised features for consistent input distribution
        out['exist_logits'] = self.exist_head(p3_norm)                 # [B, L]

        # ── Strip Proposals (CULane / OpenLane only) ──────────────────────────
        if self.strip_head is not None:
            out['proposals'] = self.strip_head(p3_norm)

        return out


# ═══════════════════════════════════════════════════════════════════════════════
# Smoke Test
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import sys

    preset = sys.argv[1] if len(sys.argv) > 1 else "tusimple"
    cfg_map = {
        "tusimple": ModelConfig.tusimple,
        "culane":   ModelConfig.culane,
        "openlane": ModelConfig.openlane,
    }

    if preset not in cfg_map:
        print(f"Unknown preset '{preset}'. Valid: {list(cfg_map)}")
        sys.exit(1)

    cfg = cfg_map[preset]()

    print(f"\n{'='*60}")
    print(f"  Preset: {preset}")
    print(cfg.summary())
    print(f"{'='*60}\n")

    model = LaneNet(cfg)
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total:,}  ({total/1e6:.2f}M)\n")

    H, W  = cfg.input_size
    dummy = torch.randn(2, 3, H, W)

    model.eval()
    with torch.no_grad():
        result = model(dummy)

    print("Output shapes:")
    for k, v in result.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                if vv is not None:
                    print(f"  proposals.{kk:10s}: {tuple(vv.shape)}")
        else:
            print(f"  {k:20s}: {tuple(v.shape)}")