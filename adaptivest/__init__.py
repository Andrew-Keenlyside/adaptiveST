"""adaptiveST: 3D structure tensors at fixed scales, or with each voxel's own sigma and rho from the image.

::

    import adaptivest as ast

    S = ast.structure_tensor(volume, sigma=1.0, rho=3.0)            # fixed scales
    S = ast.adaptive_structure_tensor(volume)                        # adaptive scales (noise measured locally)
    e = ast.eigen(S)                                                  # fa, direction, linearity, planarity
"""

from .adaptive import (
    PRECISION_DEG,
    RHO_MAX,
    RHO_MIN,
    SIGMA0,
    AdaptiveScales,
    adaptive_structure_tensor,
    auto_chunk,
    blend_halo,
    eigen_gpu,
    rho_grid,
    scale_maps_chunk,
    scale_window_at,
    sigma_grid,
    tensor_from_scales,
)
from .adaptive import scale_maps_volume as scale_maps
from .stream import stream_maps
from .tensor import COMPONENTS, dec, eigen, structure_tensor

__version__ = "0.7.0"

__all__ = [
    "COMPONENTS",
    "PRECISION_DEG",
    "RHO_MAX",
    "RHO_MIN",
    "SIGMA0",
    "AdaptiveScales",
    "adaptive_structure_tensor",
    "auto_chunk",
    "blend_halo",
    "scale_window_at",
    "dec",
    "eigen",
    "eigen_gpu",
    "rho_grid",
    "scale_maps",
    "scale_maps_chunk",
    "sigma_grid",
    "stream_maps",
    "structure_tensor",
    "tensor_from_scales",
]
