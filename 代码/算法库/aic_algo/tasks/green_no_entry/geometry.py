"""兼容层：统一几何库（实现位于 ``aic_algo.core.geometry``）。"""

from ...core.geometry import (
    PolylinePath,
    Projection,
    _point_xy,
    obb_overlap,
    obb_overlap_axes,
    point_in_obb,
    point_xy,
)

__all__ = [
    "PolylinePath", "Projection", "point_xy", "_point_xy",
    "obb_overlap", "obb_overlap_axes", "point_in_obb",
]
