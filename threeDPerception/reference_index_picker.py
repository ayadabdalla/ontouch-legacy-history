# tracker/reference_index_picker.py
from __future__ import annotations
import numpy as np
import open3d as o3d
from typing import Optional, Tuple

def _mesh_to_pcd(mesh: o3d.geometry.TriangleMesh, sample_points: int = 300_000
) -> Tuple[o3d.geometry.PointCloud, Optional[np.ndarray]]:
    """Sample a mesh to a PCD and return (pcd, face_ids_map_or_None)."""
    pcd = mesh.sample_points_uniformly(sample_points=sample_points)
    return pcd, None  # (we don't need mapping for indices; we pick on pcd)

def pick_reference_indices_on_geometry(
    geom: o3d.geometry.Geometry,
    window_title: str = "Pick target points (Shift+Click) — press Q when done",
    sample_points: int = 300_000,
) -> np.ndarray:
    """
    Open an interactive window to pick reference indices on the TARGET geometry.
    Works with either TriangleMesh or PointCloud.

    Returns:
        np.ndarray[int32] of picked point indices (order = pick order).
    """
    if isinstance(geom, o3d.geometry.TriangleMesh):
        pcd, _ = _mesh_to_pcd(geom, sample_points=sample_points)
        print('Mesh converted to PCD in picking reference')
    elif isinstance(geom, o3d.geometry.PointCloud):
        pcd = geom
        print('Using provided PointCloud for picking reference')
    else:
        raise TypeError("Geometry must be TriangleMesh or PointCloud")
    print(np.asarray(pcd.points, dtype=np.float32).shape)

    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window(window_title)
    vis.add_geometry(pcd)
    vis.run()             # blocks until user presses 'Q'
    vis.destroy_window()

    inds = vis.get_picked_points()  # Python list[int]
    return np.asarray(inds, dtype=np.int32)
