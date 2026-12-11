"""The `show` command on graph datasets (rendered off-screen)."""

import numpy as np
import pytest

from me_project_speit.datasets.graph import (
    GraphDataset,
    edges_from_connectivity,
    tetrahedra_from_edges,
)
from me_project_speit.visualization import graph_plotter, plot_fields


def delaunay(seed: int, n: int):
    """A random tetrahedral mesh: Delaunay triangulation of points in the unit cube."""
    from scipy.spatial import Delaunay

    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    points = np.vstack([corners, np.random.default_rng(seed).uniform(size=(n, 3))])
    return points, Delaunay(points).simplices


def toy_graph() -> GraphDataset:
    """Three simulations on random meshes of 28, 38 and 48 nodes."""
    spec = GraphDataset.build_spec()
    nodes, edges = [], []
    for sim, n in enumerate((20, 30, 40)):
        points, tets = delaunay(sim, n)
        values = np.zeros((len(points), 1 + spec.n_columns))
        values[:, 0] = sim
        values[:, [1 + spec.input_names.index(c) for c in "xyz"]] = points
        values[:, -1] = 20 + 50 * points[:, 0]
        nodes.append(values)
        src, dst = edges_from_connectivity(tets)
        edges.append(np.column_stack([np.full(len(src), sim), src, dst]))
    return GraphDataset._from_blocks(spec, np.vstack(nodes), np.vstack(edges))


def test_tetrahedra_are_rebuilt():
    points, tets = delaunay(7, 150)
    rebuilt = tetrahedra_from_edges(points, *edges_from_connectivity(tets))
    expected = {tuple(sorted(t)) for t in tets.tolist()}
    found = {tuple(sorted(t)) for t in rebuilt.tolist()}
    assert expected <= found  # no element is missed
    assert len(found - expected) <= 0.01 * len(expected)


@pytest.mark.parametrize("half, y_max", [(False, 1.0), (True, 0.5)])
def test_graph_plotter(half, y_max):
    pytest.importorskip("pyvista")
    plotter = graph_plotter(toy_graph(), 2, (20, 70), half=half, off_screen=True)
    surfaces = [a.mapper.dataset for a in plotter.actors.values()
                if getattr(getattr(a, "mapper", None), "dataset", None) is not None]
    assert any(m.n_cells > 0 and m.bounds[3] == pytest.approx(y_max) for m in surfaces)
    assert plotter.screenshot(return_img=True).std() > 0
    plotter.close()


def test_unknown_id(tmp_path):
    path = toy_graph().save(tmp_path / "toy.csv")
    with pytest.raises(ValueError, match="ids 0 to 2"):
        plot_fields(path, ids=[0, 3])


def test_half_is_for_graphs_only(tmp_path):
    from me_project_speit.datasets.field import FieldDataset

    spec = FieldDataset.build_spec(["T0", "Phi0", "h"])
    path = FieldDataset(np.ones((3, 3), np.float32), np.ones((3, 560), np.float32), spec).save(tmp_path / "f.csv")
    with pytest.raises(ValueError, match="graph"):
        plot_fields(path, half=True)
