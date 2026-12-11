"""3D visualisation of stored temperature fields (requires ``EasyFEA``)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .datasets import load_dataset
from .datasets.graph import tetrahedra_from_edges
from .simulations import CubeSimulation, config

DEFAULT_COORD = Path("data") / "coord.npy"
COLORMAP = "jet"  # temperature scale of `show`: blue (cold), green, yellow, red (hot)


def graph_plotter(data, sim: int, clim, half: bool = False, off_screen: bool = False):
    """PyVista window showing the mesh of simulation ``sim`` of a graph dataset.

    A graph dataset stores nodes and connections, not the elements, which are
    rebuilt with :func:`~.datasets.graph.tetrahedra_from_edges`. With ``half``,
    the part is cut at y = 0.5 (the side y <= 0.5 is kept) to see inside.
    """
    import pyvista as pv

    start, stop = data.node_start[sim], data.node_stop[sim]
    names = data.spec.input_names
    X = data.X[start:stop]
    coords = np.ascontiguousarray(X[:, [names.index(c) for c in "xyz"]], dtype=float)
    first, last = data.edge_start[sim], data.edge_stop[sim]
    tets = tetrahedra_from_edges(coords, data.edge_src[first:last], data.edge_dst[first:last])
    if not len(tets):
        raise ValueError(f"Simulation {sim}: no tetrahedron can be rebuilt from its connections.")

    cells = np.column_stack([np.full(len(tets), 4), tets]).ravel()
    grid = pv.UnstructuredGrid(cells, np.full(len(tets), pv.CellType.TETRA), coords)
    grid.point_data["T"] = np.asarray(data.Y[start:stop, 0], dtype=float)
    if half:
        grid = grid.clip(normal="y", origin=(0.5, 0.5, 0.5), invert=True)

    plotter = pv.Plotter(off_screen=off_screen, title=f"Simulation {sim}")
    plotter.add_mesh(
        grid.extract_surface(algorithm="dataset_surface"), scalars="T", cmap=COLORMAP, clim=clim,
        show_edges=True, edge_color="#5b6270", line_width=1,
        scalar_bar_args={"title": "T (°C)", "fmt": "%.3g", "vertical": True, "position_x": 0.88,
                         "position_y": 0.2, "width": 0.06, "height": 0.6},
    )

    values = ", ".join(
        f"{n}={X[0, i]:.4g}" for i, n in enumerate(names) if n not in ("x", "y", "z", "heated")
    )
    info = f"simulation {sim}: {len(coords)} nodes\n{values}"
    if half:
        info += "\ncut at y = 0.5"
    plotter.add_text(info, position="upper_left", font_size=9)
    plotter.add_axes()
    plotter.camera_position = "iso"
    return plotter


def plot_fields(
    dataset: str | Path,
    ids: Sequence[int] = (0, 1),
    coord_file: str | Path = DEFAULT_COORD,
    half: bool = False,
) -> None:
    """Plot the temperature field of the simulations ``ids`` of a dataset.

    All plots share the same colour limits so they can be compared. For a fixed
    mesh, it is rebuilt and checked against the node coordinates in
    ``coord_file``. The meshes of a graph dataset are rebuilt from their
    connections (see :func:`graph_plotter`). ``half`` applies to graph datasets only.
    """
    data = load_dataset(dataset)
    ids = list(ids)
    unknown = [i for i in ids if not 0 <= i < len(data)]
    if unknown:
        raise ValueError(f"Unknown simulation id(s) {unknown}: the dataset has ids 0 to {len(data) - 1}.")

    if data.spec.kind == "graph":
        temperatures = np.concatenate([data.Y[data.node_start[i] : data.node_stop[i], 0] for i in ids])
        clim = (float(temperatures.min()), float(temperatures.max()))
        for i in ids:
            graph_plotter(data, i, clim, half=half).show()
        return

    if half:
        raise ValueError("--half is only available for graph datasets.")

    from EasyFEA import Models, PyVista, Simulations

    Y = data.fields()  # (n_simulations, n_nodes) whatever the kind
    mesh, _ = CubeSimulation.build_mesh()

    if data.spec.output_kind != "nodal_temperature" or Y.shape[1] != mesh.Nn:
        raise ValueError(
            f"Dataset '{data.spec.name}' ({data.spec.describe()}) cannot be plotted "
            f"on the built-in mesh ({mesh.Nn} nodes, nodal temperature)."
        )

    coord_file = Path(coord_file)
    if coord_file.exists():
        coord = np.load(coord_file)
        if not np.allclose(mesh.coord, coord):
            raise ValueError(
                f"The rebuilt mesh does not match the node coordinates in {coord_file}. "
                "Node numbering depends on the gmsh version: use the same version as "
                "the one that generated the dataset, or regenerate the dataset."
            )

    model = Models.Thermal(k=config.CONDUCTIVITY, c=config.CP, thickness=1)
    simu = Simulations.Thermal(mesh, model)

    clim = (Y[ids].min(), Y[ids].max())

    for i in ids:
        PyVista.Plot(
            simu,
            Y[i],
            plotMesh=True,
            nodeValues=True,
            clim=clim,
            cmap=COLORMAP,
            colorbarTitle="Temperature (°C)",
        ).show()
