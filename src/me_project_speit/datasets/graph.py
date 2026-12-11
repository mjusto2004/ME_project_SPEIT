"""``graph`` datasets: random "sponge" cubes, with the node connections of each mesh.

Each simulation is a unit cube from which random spherical holes were removed,
so every simulation has its own mesh (its own number of nodes and edges). Heat
enters through one random face and convection acts on every boundary.

Two files share the same stem (compact ``.npz`` format, default):

- ``name.npz``: compressed archive with deduplicated per-simulation parameters
  ``sim_params`` (``T0, Phi0, h`` stored once per simulation), per-node inputs
  ``node_inputs`` (``x, y, z, heated``; ``heated`` is ``1`` on the heated face,
  ``-1`` on other exterior/boundary nodes, and ``0`` in the interior), targets
  ``Y`` (``T``), node/edge counts per simulation, and local directed edge
  indices ``edge_src`` / ``edge_dst`` (both directions).
- ``name.json``: the :class:`DatasetSpec` (``kind = "graph"``).

Legacy 3-file datasets (``name.csv`` + ``name_edges.npz`` + ``name.json``) are
still read transparently by :func:`load_dataset`.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..simulations import config
from ..utils import parallel_map
from .base import Dataset, DatasetSpec, Split, register_dataset, save_spec, split_indices

MAX_TRIES = 20  # redraws allowed per simulation when a random sponge is invalid
EXTRA_INPUTS = ["x", "y", "z", "heated"]  # per-node inputs added to the parameters
MESH_PARAMS = ("r", "res")  # varied to build the mesh, never stored as model inputs


def edges_from_connectivity(connect: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Node-to-node connections of a mesh.

    Two nodes are connected if they belong to the same element. Every
    connection is returned in both directions, without duplicates.

    Parameters
    ----------
    connect : array (n_elements, nodes_per_element)
        Node indices of each element (4 for tetrahedra).

    Returns
    -------
    src, dst : arrays (n_edges,)
        ``src[k] -> dst[k]`` is the k-th directed connection.
    """
    pairs = [connect[:, [i, j]] for i, j in combinations(range(connect.shape[1]), 2)]
    pairs = np.unique(np.sort(np.vstack(pairs), axis=1), axis=0)  # undirected, unique
    src = np.concatenate([pairs[:, 0], pairs[:, 1]])
    dst = np.concatenate([pairs[:, 1], pairs[:, 0]])
    return src, dst


_TET_FACES = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))


def _signed_volume(a, b, c, d) -> np.ndarray:
    """Six times the signed volume of the tetrahedra ``(a, b, c, d)``, arrays (n, 3)."""
    return np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))


def _pairs_within(tree, centres, radii) -> tuple[np.ndarray, np.ndarray]:
    """Pairs ``(i, j)``: point ``j`` of ``tree`` lies within ``radii[i]`` of ``centres[i]``."""
    hits = tree.query_ball_point(centres, radii)
    count = np.fromiter((len(h) for h in hits), int, len(hits))
    found = np.fromiter((j for h in hits for j in h), int, int(count.sum()))
    return np.repeat(np.arange(len(hits)), count), found


def tetrahedra_from_edges(coords: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Rebuild the tetrahedra of a mesh from its node connections (for display).

    A dataset only stores the connections. Every tetrahedron is a group of 4
    nodes all connected to each other, but some such groups are not elements.
    They are removed with two properties of a valid mesh: no connection crosses
    the face of an element, and no element contains another node. This is a
    reconstruction, not the original element table: on the gmsh meshes it was
    checked on, no element was missing, but a few extra ones could remain.

    Returns an array (n_tetrahedra, 4) of node indices.
    """
    from scipy.spatial import cKDTree

    x = np.asarray(coords, dtype=float)
    once = src < dst  # each connection is stored in both directions
    edges = np.column_stack([src[once], dst[once]])

    # groups of 4 connected nodes a < b < c < d
    higher = [set() for _ in range(len(x))]
    for a, b in edges.tolist():
        higher[a].add(b)
    groups = []
    for a in range(len(x)):
        for b in higher[a]:
            common = higher[a] & higher[b]
            for c in common:
                groups.extend((a, b, c, d) for d in common & higher[c])
    cand = np.array(groups, dtype=np.int64).reshape(-1, 4)
    if not len(cand):
        return cand

    # 1. remove the groups with a face crossed by a connection
    tri = np.sort(cand[:, _TET_FACES].reshape(-1, 3), axis=1)
    tri, which = np.unique(tri, axis=0, return_inverse=True)
    which = which.reshape(-1, 4)
    centre = x[tri].mean(axis=1)
    reach = np.linalg.norm(x[tri] - centre[:, None], axis=2).max(axis=1)
    half_length = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1).max() / 2
    tree = cKDTree(x[edges].mean(axis=1))
    crossed = np.zeros(len(tri), bool)
    for s in range(0, len(tri), 20_000):  # in blocks, to limit memory
        t, e = _pairs_within(tree, centre[s : s + 20_000], reach[s : s + 20_000] + half_length)
        t += s
        apart = ~(edges[e][:, :, None] == tri[t][:, None, :]).any(axis=(1, 2))
        t, e = t[apart], e[apart]
        a, b, c = (x[tri[t, k]] for k in range(3))
        p, q = x[edges[e, 0]], x[edges[e, 1]]
        side_p, side_q = _signed_volume(a, b, c, p), _signed_volume(a, b, c, q)
        turns = np.stack(
            [_signed_volume(p, q, a, b), _signed_volume(p, q, b, c), _signed_volume(p, q, c, a)]
        )
        through = (side_p * side_q < 0) & (np.abs(side_p) > 1e-12) & (np.abs(side_q) > 1e-12)
        crossed[t[through & ((turns > 0).all(axis=0) | (turns < 0).all(axis=0))]] = True
    cand = cand[~crossed[which].any(axis=1)]

    # 2. remove the flat groups, then those containing another node
    total = _signed_volume(*(x[cand[:, i]] for i in range(4)))
    cand = cand[np.abs(total) > 1e-12]
    centre = x[cand].mean(axis=1)
    reach = np.linalg.norm(x[cand] - centre[:, None], axis=2).max(axis=1)
    k, n = _pairs_within(cKDTree(x), centre, reach)
    other = ~(cand[k] == n[:, None]).any(axis=1)
    k, n = k[other], n[other]
    corners = [x[cand[k, i]] for i in range(4)]
    total = _signed_volume(*corners)
    weights = np.stack(
        [_signed_volume(*(x[n] if j == i else corners[j] for j in range(4))) / total for i in range(4)]
    )
    contains = np.zeros(len(cand), bool)
    contains[k[(weights > 1e-6).all(axis=0)]] = True
    return cand[~contains]


def edges_path(csv_path: str | Path) -> Path:
    csv_path = Path(csv_path)
    return csv_path.with_name(csv_path.stem + "_edges.npz")


@register_dataset("graph")
class GraphDataset(Dataset):
    """Variable-size graphs. ``X``/``Y`` hold the node rows of all simulations.

    Attributes
    ----------
    sim : array (rows,)
        Simulation id of each node row (sorted, 0..n_simulations-1).
    edge_sim, edge_src, edge_dst : arrays (total_edges,)
        Connections of all simulations (local node indices, see module doc).
    """

    file_extension = ".npz"
    params = config.SPONGE_PARAMS
    default_params = ("T0", "Phi0", "h")
    # Unit: simulations. One has ~80k edges and the GNN keeps several activations
    # per edge and per layer: a large batch overflows GPU memory (and can freeze the PC).
    default_batch_size = 2

    def __init__(self, X, Y, spec, sim, edge_sim, edge_src, edge_dst):
        super().__init__(X, Y, spec)
        self.sim = sim
        self.edge_sim, self.edge_src, self.edge_dst = edge_sim, edge_src, edge_dst
        # Where the rows / edges of each simulation start and stop.
        self.node_stop = np.cumsum(np.bincount(sim))
        self.node_start = self.node_stop - np.bincount(sim)
        self.edge_stop = np.cumsum(np.bincount(edge_sim, minlength=len(self.node_stop)))
        self.edge_start = self.edge_stop - np.bincount(edge_sim, minlength=len(self.node_stop))

    def __len__(self) -> int:
        return len(self.node_stop)

    # ---- hooks of Dataset ---------------------------------------------------
    @classmethod
    def check_params(cls, input_names) -> list[str]:
        """Validate stored input parameter names (mesh parameters ``r``, ``res`` are not stored)."""
        names = list(input_names)
        variable = {k: v for k, v in config.ranges(cls.params).items() if k not in MESH_PARAMS}
        unknown = [n for n in names if n not in variable]
        if unknown:
            raise ValueError(
                f"Unknown input parameter(s) {unknown} for kind '{cls.kind}'; "
                f"available: {sorted(variable)}"
            )
        if len(set(names)) != len(names):
            raise ValueError("Duplicate input parameters.")
        return names

    @classmethod
    def _split_ranges(cls, ranges: dict[str, tuple[float, float]] | None):
        """Separate mesh-generation ranges (``r``, ``res``) from stored input ranges."""
        mesh_ranges = {k: cls.params[k].range for k in MESH_PARAMS}
        input_ranges = {}
        for name, (lo, hi) in (ranges or {}).items():
            if name in MESH_PARAMS:
                if lo > hi:
                    raise ValueError(f"Range of '{name}': {lo} > {hi}.")
                mesh_ranges[name] = (lo, hi)
            else:
                input_ranges[name] = (lo, hi)
        return mesh_ranges, input_ranges

    @classmethod
    def build_spec(cls, input_names=default_params, name: str = "sponge") -> DatasetSpec:
        names = cls.check_params(input_names)
        return DatasetSpec(
            name=name,
            input_names=names + EXTRA_INPUTS,
            n_outputs=1,
            mesh_id="variable",
            input_ranges=cls.ranges(names),
            kind=cls.kind,
            rows_per_sample=None,  # varies from one simulation to the next
        )

    @classmethod
    def simulation_rows(cls, spec, params):
        raise NotImplementedError(
            "A graph simulation also returns its edges and needs random holes: "
            "use GraphDataset.generate()."
        )

    def fields(self):
        raise NotImplementedError("Graph datasets have one mesh per simulation: no common field.")

    # ---- generation ---------------------------------------------------------
    @classmethod
    def generate(
        cls, n, input_names=None, name="sponge", seed=None, verbose=True, workers=1, ranges=None
    ) -> "GraphDataset":
        """Run ``n`` simulations on random sponges, in ``workers`` processes.

        Each simulation has its own random generator (made from ``seed``), so
        the dataset is the same whatever the number of workers. See
        :meth:`_simulate` for what is drawn.
        """
        mesh_ranges, input_ranges = cls._split_ranges(ranges)
        spec = cls.with_ranges(cls.build_spec(input_names or cls.default_params, name=name), input_ranges)
        seeds = np.random.SeedSequence(seed).spawn(n)  # one independent seed per simulation

        node_blocks, edge_blocks = [], []
        results = parallel_map(cls._simulate, [spec] * n, seeds, [mesh_ranges] * n, workers=workers)
        for i, (nodes, edges) in enumerate(results):
            node_blocks.append(np.column_stack([np.full(len(nodes), i), nodes]))
            edge_blocks.append(np.column_stack([np.full(len(edges), i), edges]))
            if verbose:
                print(f"Simulation {i + 1}/{n} done ({len(nodes)} nodes, {len(edges)} directed edges)")

        return cls._from_blocks(spec, np.vstack(node_blocks), np.vstack(edge_blocks))

    @classmethod
    def _simulate(
        cls,
        spec: DatasetSpec,
        seed,
        mesh_ranges: dict[str, tuple[float, float]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """One simulation on a random sponge (run in a worker process).

        Draws the parameters of ``spec`` in their ranges (the others keep their
        default), the mesh parameters (``r``, ``res``) in ``mesh_ranges``, then
        1..``MAX_HOLES`` hole centres and the heated face. A draw giving an
        invalid mesh (the holes cut the cube in several pieces) is redrawn.

        Returns the node rows ``[inputs..., output]`` and the edges ``[src, dst]``
        (without the simulation number, added by :meth:`generate`).
        """
        from ..simulations import SpongeSimulation

        mesh_ranges = mesh_ranges or {k: config.SPONGE_PARAMS[k].range for k in MESH_PARAMS}
        rng = np.random.default_rng(seed)
        for _ in range(MAX_TRIES):
            params = {k: rng.uniform(*spec.input_ranges[k]) for k in spec.input_ranges}
            mesh_params = {k: rng.uniform(*mesh_ranges[k]) for k in mesh_ranges}
            for group in (params, mesh_params):
                for k in group:
                    if config.SPONGE_PARAMS[k].integer:
                        group[k] = int(round(group[k]))
            holes = rng.uniform(size=(int(rng.integers(1, config.MAX_HOLES + 1)), 3))
            face = int(rng.integers(0, len(config.FACES)))
            result = SpongeSimulation.run(holes, face, **params, **mesh_params)
            if result is not None:
                break
        else:
            raise RuntimeError(f"No valid sponge after {MAX_TRIES} draws.")

        temperature, coord, connect, heated = result
        src, dst = edges_from_connectivity(connect)
        values = np.array([params[k] for k in spec.input_ranges])
        nodes = np.hstack(
            [np.tile(values, (len(coord), 1)), coord, heated[:, None], temperature[:, None]]
        )
        return nodes, np.column_stack([src, dst])

    @classmethod
    def _from_blocks(cls, spec, nodes: np.ndarray, edges: np.ndarray) -> "GraphDataset":
        """Build a dataset from the node table ``[sim, inputs..., output]`` and edges ``[sim, src, dst]``."""
        return cls(
            X=nodes[:, 1 : 1 + spec.n_inputs].astype(np.float32),
            Y=nodes[:, 1 + spec.n_inputs :].astype(np.float32),
            spec=spec,
            sim=nodes[:, 0].astype(np.int64),
            edge_sim=edges[:, 0].astype(np.int64),
            edge_src=edges[:, 1].astype(np.int64),
            edge_dst=edges[:, 2].astype(np.int64),
        )

    # ---- files --------------------------------------------------------------
    @staticmethod
    def _column_groups(spec: DatasetSpec) -> tuple[list[int], list[int]]:
        """Indices of per-simulation parameter columns vs per-node columns in ``spec.input_names``."""
        sim_cols = [i for i, n in enumerate(spec.input_names) if n not in EXTRA_INPUTS]
        node_cols = [i for i, n in enumerate(spec.input_names) if n in EXTRA_INPUTS]
        return sim_cols, node_cols

    @classmethod
    def from_csv(cls, path, spec) -> "GraphDataset":
        path = Path(path)
        if path.suffix == ".npz":
            return cls._from_npz(path, spec)
        nodes = np.loadtxt(path, delimiter=",", ndmin=2)
        if nodes.shape[1] != 1 + spec.n_columns:
            raise ValueError(
                f"{path.name}: expected {1 + spec.n_columns} columns (sim + {spec.n_inputs} "
                f"inputs + {spec.n_outputs} outputs), got {nodes.shape[1]}"
            )
        if not np.isfinite(nodes).all():
            raise ValueError("Dataset contains NaN or infinite values.")
        sim = nodes[:, 0].astype(np.int64)
        if (np.diff(sim) < 0).any() or sim[0] != 0 or (np.diff(sim) > 1).any():
            raise ValueError(f"{path.name}: the 'sim' column must be 0, 1, 2... with contiguous rows.")
        if sim[-1] + 1 < 3:
            raise ValueError("At least 3 simulations are required.")

        edge_file = edges_path(path)
        if not edge_file.exists():
            raise ValueError(f"Missing edges file '{edge_file.name}' next to {path.name}.")
        with np.load(edge_file) as f:
            edges = np.column_stack([f["sim"], f["src"], f["dst"]])
        n_nodes = np.bincount(sim)
        if edges[:, 0].max() >= len(n_nodes) or (edges[:, 1:].max(axis=1) >= n_nodes[edges[:, 0]]).any():
            raise ValueError(f"{edge_file.name}: an edge points to a node outside its simulation.")
        return cls._from_blocks(spec, nodes, edges)

    @classmethod
    def _from_npz(cls, path: Path, spec: DatasetSpec) -> "GraphDataset":
        sim_cols, node_cols = cls._column_groups(spec)
        with np.load(path) as f:
            sim_params = np.asarray(f["sim_params"], dtype=np.float32)
            node_counts = np.asarray(f["node_counts"], dtype=np.int64)
            node_inputs = np.asarray(f["node_inputs"], dtype=np.float32)
            Y = np.asarray(f["Y"], dtype=np.float32)
            edge_counts = np.asarray(f["edge_counts"], dtype=np.int64)
            edge_src = np.asarray(f["edge_src"], dtype=np.int64)
            edge_dst = np.asarray(f["edge_dst"], dtype=np.int64)

        n_sims = len(node_counts)
        if n_sims < 3:
            raise ValueError("At least 3 simulations are required.")
        n_nodes = int(node_counts.sum())
        n_edges = int(edge_counts.sum())
        if sim_params.shape != (n_sims, len(sim_cols)):
            raise ValueError(
                f"{path.name}: sim_params has shape {sim_params.shape}, expected {(n_sims, len(sim_cols))}."
            )
        if node_inputs.shape != (n_nodes, len(node_cols)):
            raise ValueError(
                f"{path.name}: node_inputs has shape {node_inputs.shape}, expected {(n_nodes, len(node_cols))}."
            )
        if Y.shape != (n_nodes, spec.n_outputs):
            raise ValueError(f"{path.name}: Y has shape {Y.shape}, expected {(n_nodes, spec.n_outputs)}.")
        if edge_counts.shape != (n_sims,) or len(edge_src) != n_edges or len(edge_dst) != n_edges:
            raise ValueError(f"{path.name}: edge arrays do not match edge_counts.")
        if not (np.isfinite(sim_params).all() and np.isfinite(node_inputs).all() and np.isfinite(Y).all()):
            raise ValueError("Dataset contains NaN or infinite values.")

        sim = np.repeat(np.arange(n_sims, dtype=np.int64), node_counts)
        edge_sim = np.repeat(np.arange(n_sims, dtype=np.int64), edge_counts)
        if n_edges and (
            (edge_src < 0).any()
            or (edge_dst < 0).any()
            or (edge_src >= node_counts[edge_sim]).any()
            or (edge_dst >= node_counts[edge_sim]).any()
        ):
            raise ValueError(f"{path.name}: an edge points to a node outside its simulation.")

        X = np.empty((n_nodes, spec.n_inputs), dtype=np.float32)
        if sim_cols:
            X[:, sim_cols] = np.repeat(sim_params, node_counts, axis=0)
        if node_cols:
            X[:, node_cols] = node_inputs
        return cls(X=X, Y=Y, spec=spec, sim=sim, edge_sim=edge_sim, edge_src=edge_src, edge_dst=edge_dst)

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".npz":
            sim_cols, node_cols = self._column_groups(self.spec)
            node_counts = (self.node_stop - self.node_start).astype(np.int64)
            edge_counts = (self.edge_stop - self.edge_start).astype(np.int64)
            sim_params = self.X[self.node_start][:, sim_cols].astype(np.float32)
            node_inputs = self.X[:, node_cols].astype(np.float32)
            np.savez_compressed(
                path,
                sim_params=sim_params,
                node_counts=node_counts,
                node_inputs=node_inputs,
                Y=self.Y.astype(np.float32),
                edge_counts=edge_counts,
                edge_src=self.edge_src.astype(np.int32),
                edge_dst=self.edge_dst.astype(np.int32),
            )
            save_spec(self.spec, path)
            return path
        nodes = np.column_stack([self.sim, self.X, self.Y])
        np.savetxt(path, nodes, delimiter=",", fmt=["%d"] + ["%.9g"] * (nodes.shape[1] - 1))
        np.savez_compressed(
            edges_path(path), sim=self.edge_sim, src=self.edge_src, dst=self.edge_dst
        )
        save_spec(self.spec, path)
        return path

    # ---- training support ---------------------------------------------------
    def split(self, seed: int, test_frac: float = 0.15, val_frac: float = 0.15) -> Split:
        """Split the simulations, then return the node rows of each subset."""
        by_sim = split_indices(len(self), seed, test_frac, val_frac)  # simulation ids
        rows = lambda sims: np.flatnonzero(np.isin(self.sim, sims))
        return Split(train=rows(by_sim.train), val=rows(by_sim.val), test=rows(by_sim.test))

    def count_simulations(self, row_indices) -> int:
        return len(np.unique(self.sim[row_indices]))

    def make_loader(self, X, Y, row_indices, batch_size, shuffle, pin_memory=False):
        """Batches of whole graphs ``(x, edge_index, y)``.

        ``batch_size`` is a number of *simulations*. Their nodes are
        concatenated and their edge indices shifted by the number of nodes
        before them, so that one batch is a single big graph made of
        disconnected pieces.
        """
        simulations = np.unique(self.sim[row_indices]).tolist()

        def collate(batch):
            xs, ys, srcs, dsts, offset = [], [], [], [], 0
            for s in batch:
                a, b = self.node_start[s], self.node_stop[s]
                c, d = self.edge_start[s], self.edge_stop[s]
                xs.append(X[a:b])
                ys.append(Y[a:b])
                srcs.append(self.edge_src[c:d] + offset)
                dsts.append(self.edge_dst[c:d] + offset)
                offset += b - a
            edge_index = np.stack([np.concatenate(srcs), np.concatenate(dsts)])
            return (
                torch.from_numpy(np.concatenate(xs)),
                torch.from_numpy(edge_index),
                torch.from_numpy(np.concatenate(ys)),
            )

        return DataLoader(simulations, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)
