import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict, Optional

from config import ModelConfig


# ═══════════════════════════════════════════════════════════════════════════════
# Dice Loss  (for segmentation)
# ═══════════════════════════════════════════════════════════════════════════════

class DiceLoss(nn.Module):
    """
    Soft Dice loss for binary segmentation.
    Complements BCE by focusing on region overlap rather than pixel accuracy.
    Robust to class imbalance (lanes are thin → very few positive pixels).
    """
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # pred, target: [B, 1, H, W] both in [0, 1]
        p = pred.flatten(1)
        t = target.flatten(1)
        inter = (p * t).sum(dim=1)
        union = p.sum(dim=1) + t.sum(dim=1)
        dice  = (2.0 * inter + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


# ═══════════════════════════════════════════════════════════════════════════════
# Bezier GT Fitting Utility  (run OFFLINE to generate training targets)
# ═══════════════════════════════════════════════════════════════════════════════

def fit_bezier_ctrl_pts(points_xy: torch.Tensor, num_ctrl: int) -> torch.Tensor:
    """
    Least-squares fit of Bezier control points to a polyline.
    Run this OFFLINE on your dataset to generate GT control point targets.
    Do NOT call during training forward passes.

    Args:
        points_xy: [N, 2]  normalized lane points (x, y) ∈ [0, 1]
        num_ctrl:  number of control points  (4=cubic, 5=quartic, 6=quintic)

    Returns:
        ctrl_pts: [num_ctrl, 2]  fitted control points, clamped to [0, 1]

    Notes:
        - Parameterization is arc-length based (more stable than uniform t)
        - Uses torch.linalg.lstsq (requires PyTorch ≥ 1.9)
        - For robustness, filter out lanes with fewer than num_ctrl+2 valid points
          before calling this function
    """
    from math import comb

    N      = points_xy.shape[0]
    degree = num_ctrl - 1

    # Arc-length parameterization: t_i proportional to cumulative distance
    diffs  = torch.diff(points_xy, dim=0)           # [N-1, 2]
    dists  = diffs.norm(dim=1)                       # [N-1]
    t_vals = torch.zeros(N, device=points_xy.device)
    t_vals[1:] = dists.cumsum(0)
    total = t_vals[-1]
    if total > 1e-6:
        t_vals = t_vals / total
    else:
        t_vals = torch.linspace(0, 1, N, device=points_xy.device)

    # Bernstein basis matrix  [N, num_ctrl]
    B_mat = torch.zeros(N, num_ctrl, device=points_xy.device)
    for i in range(num_ctrl):
        coeff       = float(comb(degree, i))
        B_mat[:, i] = coeff * (t_vals ** i) * ((1.0 - t_vals) ** (degree - i))

    # Solve: B_mat @ ctrl_pts ≈ points_xy  →  normal equations
    BtB  = B_mat.T @ B_mat            # [num_ctrl, num_ctrl]
    Bty  = B_mat.T @ points_xy        # [num_ctrl, 2]
    ctrl = torch.linalg.lstsq(BtB, Bty).solution

    return ctrl.clamp(0.0, 1.0)


# ═══════════════════════════════════════════════════════════════════════════════
# Individual Loss Functions
# ═══════════════════════════════════════════════════════════════════════════════

class BezierRegressionLoss(nn.Module):
    """
    SmoothL1 loss on control points, masked by lane existence GT.

    Only lanes where exist_gt=1 contribute — prevents the model from
    being penalized for predicting anything on empty lane slots.

    SmoothL1 with β=0.1 (tighter than PyTorch default β=1.0):
      - Acts like L1 for errors > 0.1: robust to outliers (bad GT fits)
      - Acts like L2 for errors < 0.1: smooth gradients near convergence
      - Tighter β makes training more sensitive to small positional errors,
        which matters for precise lane localization
    """
    def __init__(self, beta: float = 0.1):
        super().__init__()
        self.loss_fn = nn.SmoothL1Loss(reduction='none', beta=beta)

    def forward(self,
                pred:     torch.Tensor,   # [B, L, K, 2]
                target:   torch.Tensor,   # [B, L, K, 2]
                exist_gt: torch.Tensor,   # [B, L] binary float
                ) -> torch.Tensor:

        raw    = self.loss_fn(pred, target)                      # [B, L, K, 2]
        mask   = exist_gt.unsqueeze(-1).unsqueeze(-1).float()    # [B, L, 1, 1]
        n_pos  = mask.sum() * raw.shape[2] * 2 + 1e-6           # num active values
        return (raw * mask).sum() / n_pos


class ExistenceLoss(nn.Module):
    """
    Binary cross-entropy for lane slot existence.
    pos_weight > 1 upweights positive (lane-present) samples to compensate
    for the fact that most slots are empty (especially for TUSimple max_lanes=5
    where typically only 2-4 slots are active per frame).
    """
    def __init__(self, pos_weight: float = 3.0):
        super().__init__()
        self.pos_weight_val = pos_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: [B, L] raw (no sigmoid applied in head)
        # target: [B, L] binary float
        pw = torch.tensor(self.pos_weight_val, device=logits.device)
        return F.binary_cross_entropy_with_logits(logits, target.float(), pos_weight=pw)


class SegmentationLoss(nn.Module):
    """
    50% BCE + 50% Dice for auxiliary binary lane segmentation.

    BCE:  pixel-level accuracy, efficient gradient signal
    Dice: region-level overlap, handles class imbalance (thin lanes)
    Combined: faster convergence than either alone
    """
    def __init__(self):
        super().__init__()
        self.dice = DiceLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # pred:   [B, 1, H, W] ∈ [0, 1]  (sigmoid already applied in head)
        # target: [B, 1, H, W] ∈ {0, 1}  binary float
        bce  = F.binary_cross_entropy(pred, target)
        dice = self.dice(pred, target)
        return 0.5 * bce + 0.5 * dice


class StripProposalLoss(nn.Module):
    """
    BCE on strip confidence + SmoothL1 on optional y-offset.
    Applied only when use_strip_proposals=True (CULane / OpenLane).
    """
    def forward(self,
                pred_conf:     torch.Tensor,            # [B, S, W]
                target_conf:   torch.Tensor,            # [B, S, W]
                pred_offset:   Optional[torch.Tensor],  # [B, S, W] or None
                target_offset: Optional[torch.Tensor],  # [B, S, W] or None
                ) -> torch.Tensor:
        conf_loss = F.binary_cross_entropy_with_logits(pred_conf, target_conf.float())
        if pred_offset is not None and target_offset is not None:
            off_loss = F.smooth_l1_loss(pred_offset, target_offset)
            return conf_loss + 0.5 * off_loss
        return conf_loss


# ═══════════════════════════════════════════════════════════════════════════════
# Loss Weight Schedule
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class LossWeights:
    coarse: float
    refine: float
    exist:  float
    seg:    float
    strip:  float

    def __str__(self):
        return (f"coarse={self.coarse:.2f}  refine={self.refine:.2f}  "
                f"exist={self.exist:.2f}  seg={self.seg:.2f}  strip={self.strip:.2f}")


def get_loss_weights(epoch: int, cfg: ModelConfig) -> LossWeights:
    """
    Returns phase-appropriate loss weights.

    Phase 1 (ep 0-19):
      - Train coarse head + existence + seg aux
      - Refine head weight = 0 (head is instantiated but receives 0 gradient)
      - Goal: Coarse F1 > 85% on val before proceeding to Phase 2

    Phase 2 (ep 20-39):
      - Introduce refine at full weight
      - Coarse weight halved (still trains, but takes back seat)
      - Decay seg to 0.3 (still useful scaffolding)
      - Strip proposals introduced at 0.3 (if enabled)

    Phase 3 (ep 40+):
      - Joint fine-tuning at low LR
      - Seg decayed to 0.1 (scaffolding role complete)
      - Strip at full 0.5 if enabled
    """
    seg_w   = cfg.loss_weight_seg   if cfg.use_seg_aux         else 0.0
    strip_w = cfg.loss_weight_strip if cfg.use_strip_proposals  else 0.0

    if epoch < 20:
        # Phase 1: stabilize coarse head
        return LossWeights(coarse=1.0, refine=0.0, exist=0.2,
                           seg=seg_w, strip=0.0)

    if epoch < 40:
        # Phase 2: introduce refine
        return LossWeights(coarse=0.5, refine=1.0, exist=0.2,
                           seg=max(seg_w * 0.6, 0.0),
                           strip=min(strip_w, 0.3))

    # Phase 3: joint fine-tune
    return LossWeights(coarse=0.3, refine=1.0, exist=0.1,
                       seg=max(seg_w * 0.2, 0.0),
                       strip=strip_w)


# ═══════════════════════════════════════════════════════════════════════════════
# Master Loss Module
# ═══════════════════════════════════════════════════════════════════════════════

class LaneNetLoss(nn.Module):
    """
    Combined multi-task loss with phase-aware weight scheduling.

    Call update_epoch(epoch) at the START of each epoch (not each batch).

    Targets dict must contain:
        bezier_ctrl_pts: [B, L, K, 2]   GT control points (fitted offline)
        exist_gt:        [B, L]          binary float (1 = lane present)
        seg_gt:          [B, 1, H, W]   binary float (if use_seg_aux)
        strip_conf_gt:   [B, S, W]      binary float (if use_strip_proposals)
        strip_offset_gt: [B, S, W]      float        (if use_strip_proposals + offset)
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg   = cfg
        self.epoch = 0

        self.bezier_loss = BezierRegressionLoss(beta=0.1)
        self.exist_loss  = ExistenceLoss(pos_weight=cfg.exist_pos_weight)
        self.seg_loss    = SegmentationLoss() if cfg.use_seg_aux else None
        self.strip_loss  = StripProposalLoss() if cfg.use_strip_proposals else None

    def update_epoch(self, epoch: int):
        """Call once at the start of each epoch to update loss weights."""
        self.epoch = epoch
        w = get_loss_weights(epoch, self.cfg)
        phase = 1 if epoch < 20 else (2 if epoch < 40 else 3)
        print(f"[Epoch {epoch:3d}] Phase {phase} | {w}")

    def forward(self, outputs: Dict, targets: Dict) -> tuple:
        """
        Returns:
            total_loss: scalar tensor (call .backward() on this)
            loss_dict:  dict of float scalars for logging
        """
        w       = get_loss_weights(self.epoch, self.cfg)
        device  = outputs['bezier_coarse'].device
        total   = torch.tensor(0.0, device=device)
        info    = {}

        exist_gt = targets['exist_gt']   # [B, L]

        # ── Coarse Bezier (always active) ─────────────────────────────────────
        if w.coarse > 0:
            l = self.bezier_loss(outputs['bezier_coarse'],
                                 targets['bezier_ctrl_pts'], exist_gt)
            info['loss_coarse'] = l.item()
            total = total + w.coarse * l

        # ── Refine Bezier (Phase 2+) ───────────────────────────────────────────
        if w.refine > 0 and 'bezier_refine' in outputs:
            l = self.bezier_loss(outputs['bezier_refine'],
                                 targets['bezier_ctrl_pts'], exist_gt)
            info['loss_refine'] = l.item()
            total = total + w.refine * l

        # ── Lane Existence ────────────────────────────────────────────────────
        if w.exist > 0:
            l = self.exist_loss(outputs['exist_logits'], exist_gt)
            info['loss_exist'] = l.item()
            total = total + w.exist * l

        # ── Auxiliary Segmentation ────────────────────────────────────────────
        if w.seg > 0 and self.seg_loss and 'segmentation' in outputs:
            l = self.seg_loss(outputs['segmentation'], targets['seg_gt'])
            info['loss_seg'] = l.item()
            total = total + w.seg * l

        # ── Strip Proposals ───────────────────────────────────────────────────
        if w.strip > 0 and self.strip_loss and 'proposals' in outputs:
            l = self.strip_loss(
                outputs['proposals']['conf'],
                targets['strip_conf_gt'],
                outputs['proposals'].get('offset'),
                targets.get('strip_offset_gt'),
            )
            info['loss_strip'] = l.item()
            total = total + w.strip * l

        info['loss_total'] = total.item()
        return total, info


# ═══════════════════════════════════════════════════════════════════════════════
# Smoke Test
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    from config import ModelConfig

    cfg       = ModelConfig.tusimple()
    criterion = LaneNetLoss(cfg)

    B, L, K = 2, cfg.max_lanes, cfg.num_ctrl_pts
    H, W    = cfg.input_size

    outputs = {
        'bezier_coarse': torch.rand(B, L, K, 2),
        'bezier_refine': torch.rand(B, L, K, 2),
        'exist_logits':  torch.randn(B, L),
        'segmentation':  torch.sigmoid(torch.randn(B, 1, H, W)),
    }
    targets = {
        'bezier_ctrl_pts': torch.rand(B, L, K, 2),
        'exist_gt':        torch.randint(0, 2, (B, L)).float(),
        'seg_gt':          torch.randint(0, 2, (B, 1, H, W)).float(),
    }

    print("\nLoss schedule across phases:\n")
    for epoch in [0, 19, 20, 39, 40, 60]:
        criterion.update_epoch(epoch)
        total, breakdown = criterion(outputs, targets)
        print(f"  total={total.item():.4f}  {breakdown}\n")

    # Test Bezier GT fitting
    print("Bezier GT fitting test:")
    pts   = torch.rand(20, 2)
    ctrl  = fit_bezier_ctrl_pts(pts, num_ctrl=cfg.num_ctrl_pts)
    print(f"  Input points: {pts.shape}, Fitted ctrl pts: {ctrl.shape}")
    print(f"  ctrl range: [{ctrl.min():.3f}, {ctrl.max():.3f}]  (should be in [0,1])")