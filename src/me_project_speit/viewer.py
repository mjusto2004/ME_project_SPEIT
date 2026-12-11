"""Interactive 3D view of predictions with PyVista (GPU rendering, smooth with large meshes).

One window, three linked views of the same simulation: true temperature,
prediction, signed error (pred - true). Rotating or zooming one view moves the others.

The part is drawn as a solid mesh: the reference cube mesh (needs EasyFEA), or
for graph datasets the tetrahedra rebuilt from the node connections. Without
either, only the nodes are drawn, as points.

- drag the plane (left view) to cut the part and see inside; ``c`` turns the cut on/off;
- ``Right`` / ``Left``: next / previous simulation of the list given;
- ``r``: reset the camera.

Used by ``infer`` and ``plot``; :func:`available` says whether PyVista is installed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

HELP = "drag the plane: cut   c: cut on/off   Right/Left: next/previous simulation   r: reset view"


def available() -> bool:
    try:
        import pyvista  # noqa: F401
    except ImportError:
        return False
    return True


def mesh_tetrahedra(result) -> np.ndarray | None:
    """Tetrahedra ``(n, 4)`` of the mesh of a simulation, ``None`` if unknown.

    Graph datasets: rebuilt from the node connections (see
    :func:`~.datasets.graph.tetrahedra_from_edges`). Cube datasets: those of the
    reference mesh, only if its node coordinates are those of ``result``.
    """
    if result.edges is not None:
        from .datasets.graph import tetrahedra_from_edges

        tets = tetrahedra_from_edges(result.coords, *result.edges)
        return tets if len(tets) else None

    from .simulations import CubeSimulation, config

    if len(result.coords) != config.N_NODES:
        return None
    try:
        mesh, _ = CubeSimulation.build_mesh()
    except ImportError:  # EasyFEA missing: points only
        return None
    if not np.allclose(mesh.coord, result.coords, atol=1e-5):
        return None
    return np.asarray(mesh.connect)


def _point_size(n: int) -> float:
    """Larger points on coarse meshes, smaller on fine ones (pixels)."""
    return float(np.clip(150.0 / np.cbrt(max(n, 1)), 3.0, 10.0))


class PredictionViewer:
    """Window showing ``results[index]`` (true / predicted / error), browsable with the arrow keys.

    Parameters
    ----------
    results : sequence of :class:`~.evaluation.SimulationResult` with coordinates.
    index : position in ``results`` shown first.
    label : ``label(position, result)`` -> text naming the simulation.
    half : start with the cut at y = 0.5 (shows the nodes with y <= 0.5).
    title : window title.
    off_screen : render without a window (for :meth:`screenshot`).
    show_edges : draw the mesh edges on the true / predicted panels.
    """

    PANELS = (  # panel title, colour-bar title (unique per window), colour map
        ("True temperature", "true (°C)", "inferno"),
        ("Predicted temperature", "predicted (°C)", "inferno"),
        ("Error (pred - true)", "error (°C)", "RdBu_r"),
    )

    def __init__(
        self,
        results: Sequence,
        index: int = 0,
        label: Callable[[int, object], str] | None = None,
        half: bool = False,
        title: str = "Prediction",
        off_screen: bool = False,
        show_edges: bool = True,
    ):
        import pyvista as pv

        if not results or any(r.coords is None for r in results):
            raise ValueError("The 3D viewer needs the node coordinates of every simulation.")
        self.pv = pv
        self.results, self.index = list(results), index
        self.label = label or (lambda i, r: f"simulation {r.sim}")
        self.cut = half
        self.show_edges = show_edges
        self.normal, self.origin = np.array([0.0, 1.0, 0.0]), np.array([0.5, 0.5, 0.5])
        self._ready = False
        self._grids = {}  # position in results -> solid mesh (or None), built when first shown

        self.plotter = pv.Plotter(shape=(1, 3), window_size=(1650, 620), off_screen=off_screen, title=title)
        self.plotter.set_background("white")
        self.actors = []
        for col, (name, bar, cmap) in enumerate(self.PANELS):
            self.plotter.subplot(0, col)
            self.plotter.add_text(name, position="upper_edge", font_size=11)
            actor = self.plotter.add_mesh(
                pv.PolyData(np.zeros((1, 3))), scalars=np.zeros(1), cmap=cmap,
                render_points_as_spheres=True, point_size=5, edge_color="#5b6270", line_width=1,
                scalar_bar_args={"title": bar, "vertical": True, "fmt": "%.3g", "title_font_size": 13,
                                 "label_font_size": 11, "position_x": 0.86, "position_y": 0.2,
                                 "width": 0.06, "height": 0.6},
            )
            self.actors.append(actor)
            self.plotter.add_axes(line_width=2, labels_off=False)
        self.plotter.link_views()

        self.plotter.subplot(0, 0)
        self.plotter.add_plane_widget(self._on_plane, normal="y", origin=self.origin,
                                      bounds=self._bounds(), normal_rotation=True)
        self.plotter.add_key_event("Right", lambda: self.show_index(self.index + 1))
        self.plotter.add_key_event("Left", lambda: self.show_index(self.index - 1))
        self.plotter.add_key_event("c", self._toggle_cut)
        self.show_index(index)
        self.plotter.camera_position = "iso"
        self.plotter.reset_camera()
        self.plotter.camera.zoom(0.8)
        self._ready = True

    def _bounds(self):
        xyz = np.concatenate([r.coords for r in self.results])
        lo, hi = xyz.min(0), xyz.max(0)
        return [lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]]

    # ---- interaction ---------------------------------------------------------
    def _on_plane(self, normal, origin) -> None:
        self.normal, self.origin = np.asarray(normal, float), np.asarray(origin, float)
        if self._ready:  # the widget calls back once at creation: keep the starting state
            self.cut = True
            self._update()

    def _toggle_cut(self) -> None:
        self.cut = not self.cut
        self._update()

    def show_index(self, index: int) -> None:
        self.index = index % len(self.results)
        self._update()

    # ---- drawing -------------------------------------------------------------
    def _grid(self):
        """Solid mesh of the current simulation (``None``: draw points)."""
        if self.index not in self._grids:
            r = self.results[self.index]
            if r.edges is not None and len(r.true) > 5000:
                print(f"Rebuilding the mesh of simulation {r.sim} ({len(r.true)} nodes)...", flush=True)
            tets = mesh_tetrahedra(r)
            grid = None
            if tets is not None:
                cells = np.column_stack([np.full(len(tets), 4), tets]).ravel()
                grid = self.pv.UnstructuredGrid(
                    cells, np.full(len(tets), self.pv.CellType.TETRA),
                    np.ascontiguousarray(r.coords, dtype=float),
                )
            self._grids[self.index] = grid
        return self._grids[self.index]

    def _surface(self, grid, values):
        """Outer surface of ``grid``, cut by the plane if the cut is on, coloured by ``values``."""
        part = grid.copy()
        part.point_data["values"] = np.asarray(values, float)
        if self.cut:
            part = part.clip(normal=self.normal, origin=self.origin, invert=True)
        surface = part.extract_surface(algorithm="dataset_surface")
        if surface.n_points:
            surface.set_active_scalars("values")
        return surface

    def _update(self) -> None:
        r = self.results[self.index]
        keep = np.ones(len(r.coords), bool)
        if self.cut:
            keep = (r.coords - self.origin) @ self.normal <= 0
        error = r.error
        err_lim = max(float(np.abs(error).max()), 1e-9)
        lo, hi = min(r.true.min(), r.pred.min()), max(r.true.max(), r.pred.max())
        values = ((r.true, (lo, hi)), (r.pred, (lo, hi)), (error, (-err_lim, err_lim)))
        size = _point_size(len(r.coords))
        grid = self._grid()
        for col, (actor, (v, clim)) in enumerate(zip(self.actors, values)):
            if grid is not None:
                shape = self._surface(grid, v)
            else:
                shape = self.pv.PolyData(np.ascontiguousarray(r.coords[keep], dtype=float))
                shape.point_data.set_array(np.asarray(v[keep], float), "values")
                shape.set_active_scalars("values")
            actor.mapper.SetInputData(shape)
            actor.mapper.scalar_range = clim
            actor.prop.point_size = size
            actor.prop.show_edges = self.show_edges and grid is not None and col != 2

        params = ", ".join(f"{k}={v:.4g}" for k, v in r.params.items())
        info = (
            f"{self.label(self.index, r)}  [{self.index + 1}/{len(self.results)}]\n"
            f"{params}\nMAE {r.mae:.4f}   max {r.max_abs:.4f}\n{len(r.true)} nodes"
            + ((" (cut)" if grid is not None else f" ({int(keep.sum())} shown, cut)") if self.cut else "")
        )
        self.plotter.subplot(0, 1)
        self.plotter.add_text(info, position="lower_edge", font_size=6, name="info")
        self.plotter.subplot(0, 2)
        self.plotter.add_text(HELP.replace("   ", "\n"), position="upper_right", font_size=7, name="help")
        self.plotter.render()

    # ---- output --------------------------------------------------------------
    def show(self) -> None:
        self.plotter.show()

    def screenshot(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.plotter.clear_plane_widgets()  # not part of the picture
        self.plotter.screenshot(str(path))
        self.plotter.close()
        return path
