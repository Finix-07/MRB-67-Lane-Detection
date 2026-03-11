"""
config.py — LaneNet Master Configuration
==========================================
Single source of truth for ALL architectural hyperparameters.
No values are hardcoded anywhere else in the codebase.

Quick start:
    from config import ModelConfig
    cfg = ModelConfig.tusimple()   # baseline
    cfg = ModelConfig.culane()     # urban / occluded
    cfg = ModelConfig.openlane()   # complex topology
"""

from dataclasses import dataclass, field
from typing import List, Tuple


# ─────────────────────────────────────────────────────────────────
# Backbone Registry
# Maps backbone name → HuggingFace model ID + FPN input channel dims
#
# MiT channel layout (hidden_states[1], [2], [3] = C2, C3, C4):
#   B0: [64,  160, 256]
#   B1: [128, 320, 512]   ← same dims as B2–B5
#   B2: [128, 320, 512]
#   B3: [128, 320, 512]
#   B5: [128, 320, 512]
# ─────────────────────────────────────────────────────────────────
BACKBONE_REGISTRY = {
    "mit-b0": {"hf_id": "nvidia/mit-b0", "channels": [64,  160, 256], "params_m": 3.7},
    "mit-b1": {"hf_id": "nvidia/mit-b1", "channels": [128, 320, 512], "params_m": 13.7},
    "mit-b2": {"hf_id": "nvidia/mit-b2", "channels": [128, 320, 512], "params_m": 25.4},
    "mit-b3": {"hf_id": "nvidia/mit-b3", "channels": [128, 320, 512], "params_m": 44.1},
    "mit-b5": {"hf_id": "nvidia/mit-b5", "channels": [128, 320, 512], "params_m": 81.4},
}

# ─────────────────────────────────────────────────────────────────
# Bezier Degree → Control Point Count
# Cubic   (4 pts): sufficient for TUSimple (mostly straight)
# Quartic (5 pts): intermediate
# Quintic (6 pts): needed for CULane / OpenLane (high curvature)
# ─────────────────────────────────────────────────────────────────
BEZIER_DEGREE_MAP = {
    "cubic":   4,
    "quartic": 5,
    "quintic": 6,
}


@dataclass
class ModelConfig:
    """
    All architecture and training hyperparameters in one place.
    Use the class-method presets; override individual fields as needed.

    Example:
        cfg = ModelConfig.culane()
        cfg.resa_iter = 6          # override one field
        cfg.validate()
        model = LaneNet(cfg)
    """

    # ── Backbone ──────────────────────────────────────────────────
    backbone:   str  = "mit-b0"
    pretrained: bool = True

    # ── FPN Neck ──────────────────────────────────────────────────
    fpn_out_ch: int = 128   # Uniform output channels across all FPN levels
                             # Recommended: 128 for B0, 256 for B2+

    # ── RESA+ Spatial Aggregator ──────────────────────────────────
    resa_iter:       int   = 4          # Number of recurrent propagation steps
    resa_kernel:     int   = 9          # Depthwise 1-D conv kernel size
    resa_alpha:      float = 0.5        # Gated aggregation scale
    resa_directions: List[str] = field(
        default_factory=lambda: ["up", "down"]
        # TUSimple  → ["up", "down"]            (vertical-dominant lanes)
        # CULane    → ["up", "down", "left", "right"]
        # OpenLane  → ["up", "down", "left", "right"]
    )

    # ── Lane Representation ───────────────────────────────────────
    bezier_degree: str = "cubic"   # "cubic" | "quartic" | "quintic"
    max_lanes:     int = 5         # TUSimple=5, CULane=18, OpenLane=20

    # ── Head Switches ─────────────────────────────────────────────
    use_strip_proposals: bool = False   # Disabled for TUSimple
    use_seg_aux:         bool = True    # Auxiliary segmentation always useful
    use_coarse_refine:   bool = True    # Two-stage Bezier regression

    # ── Strip Proposal Head (when enabled) ────────────────────────
    num_strips:       int  = 72
    strip_use_offset: bool = True

    # ── Training — base loss weights (overridden per phase) ───────
    loss_weight_coarse: float = 1.0
    loss_weight_refine: float = 0.0   # 0 until Phase 2
    loss_weight_exist:  float = 0.2
    loss_weight_seg:    float = 0.5
    loss_weight_strip:  float = 0.0

    exist_pos_weight: float = 3.0     # BCE pos_weight: lanes are sparse

    # ── Input Resolution ──────────────────────────────────────────
    input_size: Tuple[int, int] = (360, 640)   # (H, W)
    # TUSimple: (360, 640)   CULane: (288, 800)   OpenLane: (480, 960)

    # ── Derived Properties (read-only, never set manually) ────────
    @property
    def num_ctrl_pts(self) -> int:
        return BEZIER_DEGREE_MAP[self.bezier_degree]

    @property
    def backbone_channels(self) -> List[int]:
        return BACKBONE_REGISTRY[self.backbone]["channels"]

    @property
    def backbone_hf_id(self) -> str:
        return BACKBONE_REGISTRY[self.backbone]["hf_id"]

    # ── Validation ────────────────────────────────────────────────
    def validate(self) -> "ModelConfig":
        assert self.backbone in BACKBONE_REGISTRY, \
            f"Unknown backbone '{self.backbone}'. Valid: {list(BACKBONE_REGISTRY)}"
        assert self.bezier_degree in BEZIER_DEGREE_MAP, \
            f"Unknown bezier_degree '{self.bezier_degree}'. Valid: {list(BEZIER_DEGREE_MAP)}"
        assert self.fpn_out_ch % 2 == 0, \
            "fpn_out_ch must be even (required by PositionalEncoding2D)"
        assert self.max_lanes > 0, "max_lanes must be positive"
        valid_dirs = {"up", "down", "left", "right"}
        assert all(d in valid_dirs for d in self.resa_directions), \
            f"resa_directions must be subset of {valid_dirs}"
        return self

    def summary(self) -> str:
        lines = [
            f"  backbone      : {self.backbone}  ({BACKBONE_REGISTRY[self.backbone]['params_m']}M params)",
            f"  fpn_out_ch    : {self.fpn_out_ch}",
            f"  bezier        : {self.bezier_degree} ({self.num_ctrl_pts} ctrl pts)",
            f"  max_lanes     : {self.max_lanes}",
            f"  resa_dirs     : {self.resa_directions}",
            f"  strip_proposals: {self.use_strip_proposals}",
            f"  seg_aux       : {self.use_seg_aux}",
            f"  input_size    : {self.input_size}",
        ]
        return "\n".join(lines)

    # ── Dataset Presets ───────────────────────────────────────────
    @classmethod
    def tusimple(cls) -> "ModelConfig":
        """
        TUSimple baseline — highway, mostly straight lanes.
        Use this to validate the full pipeline before SOTA datasets.
        """
        return cls(
            backbone="mit-b0",
            fpn_out_ch=128,
            bezier_degree="cubic",
            max_lanes=5,
            resa_directions=["up", "down"],
            use_strip_proposals=False,
            use_seg_aux=True,
            input_size=(360, 640),
            exist_pos_weight=3.0,
            loss_weight_seg=0.5,
        )

    @classmethod
    def culane(cls) -> "ModelConfig":
        """
        CULane — urban driving, curved lanes, frequent occlusion.
        """
        return cls(
            backbone="mit-b2",
            fpn_out_ch=256,
            bezier_degree="quintic",
            max_lanes=18,
            resa_directions=["up", "down", "left", "right"],
            use_strip_proposals=True,
            use_seg_aux=True,
            input_size=(288, 800),
            exist_pos_weight=5.0,
            loss_weight_seg=0.3,
        )

    @classmethod
    def openlane(cls) -> "ModelConfig":
        """
        OpenLane — complex topology, 3D-aware, high curvature.
        """
        return cls(
            backbone="mit-b3",
            fpn_out_ch=256,
            bezier_degree="quintic",
            max_lanes=20,
            resa_directions=["up", "down", "left", "right"],
            use_strip_proposals=True,
            use_seg_aux=True,
            input_size=(480, 960),
            exist_pos_weight=5.0,
            loss_weight_seg=0.2,
        )