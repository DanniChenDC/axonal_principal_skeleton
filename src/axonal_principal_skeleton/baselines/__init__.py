"""Baseline decompositions used for the Table 2 comparison.

Three methods are provided as marked-SWC producers whose outputs match the
reference method-comparison layout: the complete isolated axon is kept and
retained skeleton nodes are marked with type 6.
"""

from .common import BaselineConfigError, BaselineResult
from .gao import (
    GaoConfig,
    GaoResult,
    decompose_gao,
    extract_gao_skeleton,
    load_gao_config,
)
from .liu import (
    LiuConfig,
    LiuResult,
    adaptive_spectral_clustering,
    build_simplified_nodes,
    decompose_liu,
    extract_liu_skeleton,
    load_liu_config,
)
from .petkantchin import (
    PetkantchinConfig,
    PetkantchinResult,
    decompose_markram,
    decompose_petkantchin,
    extract_petkantchin_skeleton,
    load_petkantchin_config,
)

__all__ = [
    "BaselineConfigError",
    "BaselineResult",
    "GaoConfig",
    "GaoResult",
    "LiuConfig",
    "LiuResult",
    "PetkantchinConfig",
    "PetkantchinResult",
    "adaptive_spectral_clustering",
    "build_simplified_nodes",
    "decompose_gao",
    "decompose_liu",
    "decompose_markram",
    "decompose_petkantchin",
    "extract_gao_skeleton",
    "extract_liu_skeleton",
    "extract_petkantchin_skeleton",
    "load_gao_config",
    "load_liu_config",
    "load_petkantchin_config",
]
