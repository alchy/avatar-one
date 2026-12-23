"""Zpětně kompatibilní re-export shim pro `spline_cut`, `neck_stitch` a `stitch_metrics`."""

from __future__ import annotations

from avatar_one.sdk.head.neck_stitch import (
    Attached, BandRemesh, BandSurface, _loop_theta, _periodic_interp,
    attach, bridge, hermite, laplace_region, meridians, orient_outward,
    remesh_band, zipper,
)
from avatar_one.sdk.head.stitch_metrics import (
    _onesided, band_metrics, edge_profile, meridian_jumps, profile_curvature, seam_metrics,
)
from avatar_one.sdk.head.spline_cut import (
    Basis, Cut, Frame, Rim, SurfaceModel, boundary_loops, cut_function,
    cut_levelset, describe_rim, edges_of, face_normals, fit_periodic,
    fit_surface, flood, iso_curve, outer_only, quads_to_tris, section_points,
    similarity, tri_min_angle, zone_model,
)

__all__ = [
    "Attached", "BandRemesh", "BandSurface", "Basis", "Cut", "Frame", "Rim", "SurfaceModel",
    "attach", "band_metrics", "boundary_loops", "bridge", "cut_function", "cut_levelset",
    "describe_rim", "edge_profile", "edges_of", "face_normals", "fit_periodic", "fit_surface",
    "flood", "hermite", "iso_curve", "laplace_region", "meridian_jumps", "meridians",
    "orient_outward", "outer_only", "profile_curvature", "quads_to_tris", "remesh_band",
    "seam_metrics", "section_points", "similarity", "tri_min_angle", "zipper", "zone_model",
]
