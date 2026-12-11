"""Graph datasets (variable meshes + node connections) and the GNN. No EasyFEA needed."""

import numpy as np
import pytest
import torch

from me_project_speit.datasets import (
    DatasetSpec,
    FieldDataset,
    GraphDataset,
    load_dataset,
)
from me_project_speit.datasets.graph import edges_from_connectivity
from me_project_speit.inference import Predictor
from me_project_speit.models import GNN, IncompatibleError, build_model, compatible_models
from me_project_speit.training import TrainConfig, train

SIZES = [30, 45, 38, 52, 41, 36, 60, 33]  # nodes of each synthetic simulation


def make_spec():
    return DatasetSpec(
        name="toy", input_names=["P0", "x", "y", "z", "heated"], n_outputs=1,
        mesh_id="variable", kind="graph", rows_per_sample=None,
    )


def make_graph_dataset(sizes=SIZES, seed=0):
    """Chains of nodes (i -- i+1), each simulation with its own length."""
    rng = np.random.default_rng(seed)
    nodes, edges = [], []
    for sim, n in enumerate(sizes):
        p = rng.uniform()
        coord = rng.uniform(size=(n, 3))
        heated = (np.arange(n) == 0).astype(float)
        temp = p * coord.sum(axis=1)
        nodes.append(np.column_stack([np.full(n, sim), np.full(n, p), coord, heated, temp]))
        a = np.arange(n - 1)
        edges.append(np.column_stack([np.full(2 * (n - 1), sim),
                                      np.concatenate([a, a + 1]), np.concatenate([a + 1, a])]))
    return GraphDataset._from_blocks(make_spec(), np.vstack(nodes), np.vstack(edges))


def test_edges_from_two_tetrahedra():
    # tetrahedra (0,1,2,3) and (1,2,3,4) share the triangle (1,2,3): 6 + 6 - 3 = 9 undirected edges
    src, dst = edges_from_connectivity(np.array([[0, 1, 2, 3], [1, 2, 3, 4]]))
    directed = set(zip(src.tolist(), dst.tolist()))
    assert len(src) == 18 and len(directed) == 18  # both directions, no duplicates
    assert all((b, a) in directed for a, b in directed)  # symmetric
    assert all(a != b for a, b in directed)  # no self loops
    assert (0, 4) not in directed  # nodes 0 and 4 share no element


def test_boundary_flag_values():
    from me_project_speit.simulations.sponge import boundary_flag

    # Nodes 0, 1 are heated boundary; 2, 3 are unheated exterior boundary; 4, 5 are interior.
    boundary = np.array([0, 1, 2, 3])
    heated = np.array([True, True, False, False, False, False])
    flag = boundary_flag(6, boundary, heated)
    assert flag.dtype == np.int8
    np.testing.assert_array_equal(flag, [1, 1, -1, -1, 0, 0])


def test_save_load_roundtrip(tmp_path):
    ds = make_graph_dataset()
    path = ds.save(tmp_path / "toy.csv")
    assert (tmp_path / "toy_edges.npz").exists() and (tmp_path / "toy.json").exists()
    loaded = load_dataset(path)
    assert isinstance(loaded, GraphDataset) and len(loaded) == len(SIZES)
    np.testing.assert_allclose(loaded.X, ds.X, rtol=1e-5)
    np.testing.assert_array_equal(loaded.edge_src, ds.edge_src)
    assert loaded.spec.rows_per_sample is None


def test_npz_save_load_roundtrip_deduplicates_sim_params(tmp_path):
    from me_project_speit.datasets import list_datasets, resolve_dataset

    ds = make_graph_dataset()
    path = ds.save(tmp_path / "toy.npz")
    assert path == tmp_path / "toy.npz"
    assert (tmp_path / "toy.json").exists()
    assert not (tmp_path / "toy_edges.npz").exists()
    assert not (tmp_path / "toy.csv").exists()

    # Global simulation parameters are stored once per simulation, not per node.
    with np.load(path) as f:
        assert f["sim_params"].shape == (len(SIZES), 1)
        assert f["node_inputs"].shape == (sum(SIZES), 4)
        assert f["node_counts"].tolist() == SIZES

    loaded = load_dataset(path)
    assert isinstance(loaded, GraphDataset) and len(loaded) == len(SIZES)
    np.testing.assert_array_equal(loaded.X, ds.X)
    np.testing.assert_array_equal(loaded.Y, ds.Y)
    np.testing.assert_array_equal(loaded.sim, ds.sim)
    np.testing.assert_array_equal(loaded.edge_sim, ds.edge_sim)
    np.testing.assert_array_equal(loaded.edge_src, ds.edge_src)
    np.testing.assert_array_equal(loaded.edge_dst, ds.edge_dst)

    # Discovery and resolution handle .npz and ignore legacy *_edges.npz side-files.
    assert resolve_dataset("toy", tmp_path) == path
    ds.save(tmp_path / "legacy.csv")
    listed = {p.name for p, spec, err in list_datasets(tmp_path) if err is None}
    assert listed == {"toy.npz", "legacy.csv"}


def test_train_and_evaluate_on_npz_graph(tmp_path):
    from me_project_speit.evaluation import evaluate

    path = make_graph_dataset().save(tmp_path / "toy.npz")
    result = train(TrainConfig(dataset=path, model="gnn", model_kwargs={"hidden": 8, "layers": 1},
                               epochs=2, batch_size=4, device="cpu", output_dir=tmp_path / "run"))
    assert np.isfinite(result["test_mae"])
    ev = evaluate(tmp_path / "run")
    assert len(ev.results) >= 1 and np.isfinite(ev.metrics()["sim_MAE"])


@pytest.mark.parametrize("model_name,kwargs", [
    ("gnn", {"hidden": 8, "layers": 2}),
    ("gno", {"hidden": 8, "layers": 2, "radius": 0.4, "max_neighbours": 4}),
])
def test_mixed_precision_bf16_training(tmp_path, model_name, kwargs):
    path = make_graph_dataset().save(tmp_path / "toy.npz")
    result = train(TrainConfig(
        dataset=path, model=model_name, model_kwargs=kwargs,
        epochs=2, batch_size=4, device="cpu", precision="bf16",
        output_dir=tmp_path / f"run_{model_name}",
    ))
    assert np.isfinite(result["test_mae"])
    if model_name == "gnn":
        with pytest.raises(ValueError, match="fp16 mixed precision requires CUDA"):
            train(TrainConfig(
                dataset=path, model="gnn", model_kwargs=kwargs,
                epochs=1, batch_size=4, device="cpu", precision="fp16",
                output_dir=tmp_path / "run_fp16",
            ))


def test_missing_edges_file_is_reported(tmp_path):
    path = make_graph_dataset().save(tmp_path / "toy.csv")
    (tmp_path / "toy_edges.npz").unlink()
    with pytest.raises(ValueError, match="Missing edges file"):
        load_dataset(path)


def test_split_keeps_whole_simulations():
    ds = make_graph_dataset()
    s = ds.split(seed=0)
    sims = [set(ds.sim[idx]) for idx in (s.train, s.val, s.test)]
    assert not (sims[0] & sims[1] or sims[0] & sims[2] or sims[1] & sims[2])
    for idx, group in zip((s.train, s.val, s.test), sims):
        assert len(idx) == sum(SIZES[i] for i in group)  # every node of each simulation
        assert ds.count_simulations(idx) == len(group)


def test_batch_is_one_big_graph_with_shifted_edges():
    ds = make_graph_dataset()
    rows = np.arange(len(ds.X))
    loader = ds.make_loader(ds.X, ds.Y, rows, batch_size=3, shuffle=False)
    x, edge_index, y = next(iter(loader))
    n_batch = SIZES[0] + SIZES[1] + SIZES[2]
    assert x.shape == (n_batch, 5) and y.shape == (n_batch, 1)
    assert edge_index.shape == (2, 2 * sum(n - 1 for n in SIZES[:3]))
    assert int(edge_index.max()) == n_batch - 1  # shifted, and never outside the batch
    # the second simulation's first edge starts at its first node (offset = SIZES[0])
    first_of_second = 2 * (SIZES[0] - 1)
    assert int(edge_index[0, first_of_second]) == SIZES[0]
    # edges only connect nodes with the same parameter value, i.e. of the same simulation
    assert torch.equal(x[edge_index[0], 0], x[edge_index[1], 0])


def test_gnn_shapes_and_edge_dependence():
    model = build_model("gnn", make_spec(), hidden=16, layers=2)
    x = torch.randn(10, 5)
    chain = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    other = torch.tensor([[5, 6, 7, 8], [6, 7, 8, 9]])
    out = model(x, chain)
    assert out.shape == (10, 1)
    assert not torch.allclose(out, model(x, other))  # the connections matter


def test_kinds_and_models_are_matched():
    graph = make_spec()
    assert compatible_models(graph) == ["gnn", "gno", "transolver"]
    assert "gnn" not in compatible_models(DatasetSpec("f", ["a"], 50))
    with pytest.raises(IncompatibleError, match="GraphDataset"):
        build_model("gnn", DatasetSpec("f", ["a"], 50))
    with pytest.raises(IncompatibleError, match=r"Compatible models: \['gnn', 'gno', 'transolver'\]"):
        build_model("mlp", graph)
    with pytest.raises(IncompatibleError):
        build_model("coord_mlp", graph)


def test_field_kind_rejects_sponge_parameters():
    with pytest.raises(ValueError, match="Unknown input parameter"):
        FieldDataset.build_spec(("T0", "r"))
    assert GraphDataset.build_spec().input_names == ["T0", "Phi0", "h", "x", "y", "z", "heated"]
    for mesh_param in ("r", "res"):
        with pytest.raises(ValueError, match="Unknown input parameter"):
            GraphDataset.build_spec(("T0", mesh_param))


def test_gnn_excludes_r_and_res_by_default():
    names = ["P0", "r", "res", "x", "y", "z", "heated"]
    spec = DatasetSpec(
        name="legacy", input_names=names, n_outputs=1,
        mesh_id="variable", kind="graph", rows_per_sample=None,
    )
    model = build_model("gnn", spec, hidden=8, layers=2).eval()
    assert model.ignored_inputs == ["r", "res"]
    x = torch.randn(10, len(names))
    edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    out = model(x, edges)
    changed = x.clone()
    changed[:, names.index("r")] += 10.0
    changed[:, names.index("res")] += 50.0
    assert torch.equal(out, model(changed, edges))

    full = build_model("gnn", spec, hidden=8, layers=2, exclude_inputs=[]).eval()
    assert full.ignored_inputs == []
    assert not torch.equal(full(x, edges), full(changed, edges))


def test_gnn_cli_exclude_inputs(tmp_path):
    from me_project_speit.cli import main

    path = make_graph_dataset().save(tmp_path / "toy.csv")
    main([
        "train", "--dataset", str(path), "--model", "gnn", "--hidden", "8", "--layers", "1",
        "--exclude-inputs", "heated", "--epochs", "1", "--device", "cpu",
        "--output-dir", str(tmp_path / "run"),
    ])
    predictor = Predictor(tmp_path / "run" / "best_model.pt")
    assert predictor.model.ignored_inputs == ["heated"]


def test_train_and_predict_on_graphs(tmp_path):
    path = make_graph_dataset().save(tmp_path / "toy.csv")
    result = train(TrainConfig(dataset=path, model="gnn", model_kwargs={"hidden": [16], "layers": 2},
                               epochs=3, batch_size=4, device="cpu", output_dir=tmp_path / "run"))
    assert np.isfinite(result["test_mae"])

    predictor = Predictor(result["checkpoint"])
    ds = load_dataset(path)
    a, b = ds.node_start[0], ds.node_stop[0]
    c, d = ds.edge_start[0], ds.edge_stop[0]
    out = predictor.predict(ds.X[a:b], np.stack([ds.edge_src[c:d], ds.edge_dst[c:d]]))
    assert out.shape == (b - a, 1)
    with pytest.raises(ValueError, match="edge_index"):
        predictor.predict(ds.X[a:b])


def test_plot_run_writes_figures(tmp_path):
    pytest.importorskip("matplotlib")
    from me_project_speit.plotting import plot_run
    from me_project_speit.utils import latest_run

    # coordinates of the synthetic graphs must be named x, y, z for the mesh plot
    ds = make_graph_dataset()
    ds.spec.input_names = ["P0", "x", "y", "z", "heated"]
    path = ds.save(tmp_path / "toy.csv")
    train(TrainConfig(dataset=path, model="gnn", model_kwargs={"hidden": [8], "layers": 1},
                      epochs=2, batch_size=4, device="cpu", output_dir=tmp_path / "runs" / "r1"))
    assert latest_run(tmp_path / "runs") == tmp_path / "runs" / "r1"

    saved = plot_run(tmp_path / "runs" / "r1", sample=0, half=True, save=tmp_path / "fig")
    from me_project_speit.viewer import available

    expected = ["fig_curves.png", "fig_mesh.png"] + (["fig_mesh_3d.png"] if available() else [])
    assert [p.name for p in saved] == expected
    assert all(p.stat().st_size > 1000 for p in saved)
    with pytest.raises(ValueError, match="--sample"):
        plot_run(tmp_path / "runs" / "r1", sample=99, save=tmp_path / "fig2")


# ---- options of the GNN -----------------------------------------------------
def test_default_gnn_keeps_the_original_layout():
    """Checkpoints of the original GNN (before the options) must still load."""
    model = build_model("gnn", make_spec(), hidden=8, layers=2)
    expected = {"encoder.0.weight", "encoder.0.bias", "encoder.2.weight", "encoder.2.bias",
                "head.weight", "head.bias"}
    for block in ("message", "update"):
        for i in range(2):
            expected |= {f"{block}.{i}.{j}.{p}" for j in (0, 2) for p in ("weight", "bias")}
    assert set(model.state_dict()) == expected
    assert model.state_dict()["message.0.0.weight"].shape == (8, 16)


@pytest.mark.parametrize("options", [
    {},
    {"layers": 6, "norm": "layer", "edge_features": True, "edge_update": True},  # MeshGraphNets-like
    {"aggregation": "sum", "activation": "gelu", "mlp_layers": 3, "decoder_layers": 3},
    {"aggregation": "max", "edge_update": True, "shared_weights": True, "dropout": 0.1},
    {"edge_features": True, "mlp_layers": 1, "activation": "silu"},
])
def test_gnn_options_forward_and_backward(options):
    model = build_model("gnn", make_spec(), hidden=8, **options)
    x = torch.randn(10, 5)
    edges = torch.tensor([[0, 1, 2, 3, 1, 2, 3, 4], [1, 2, 3, 4, 0, 1, 2, 3]])
    out = model(x, edges)
    assert out.shape == (10, 1) and torch.isfinite(out).all()
    out.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_shared_weights_has_one_block():
    shared = build_model("gnn", make_spec(), hidden=8, layers=10, shared_weights=True)
    assert len(shared.message) == len(shared.update) == 1


def test_edge_features_see_the_geometry():
    model = build_model("gnn", make_spec(), hidden=8, layers=2, edge_features=True)
    x = torch.randn(5, 5)
    edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    moved = x.clone()
    moved[2, 1:4] += 1.0  # move node 2 (columns x, y, z)
    assert not torch.allclose(model(x, edges)[0], model(moved, edges)[0])


def test_checkpointing_gives_the_same_results():
    torch.manual_seed(0)
    plain = build_model("gnn", make_spec(), hidden=8, layers=3, edge_update=True)
    ckpt = build_model("gnn", make_spec(), hidden=8, layers=3, edge_update=True, checkpointing=True)
    ckpt.load_state_dict(plain.state_dict())
    x = torch.randn(10, 5)
    edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    for m in (plain, ckpt):
        m.train()
        m(x, edges).square().sum().backward()
    for a, b in zip(plain.parameters(), ckpt.parameters()):
        assert torch.allclose(a.grad, b.grad, atol=1e-6)


@pytest.mark.parametrize("bad", [{"norm": "batch"}, {"aggregation": "min"}, {"activation": "x"},
                                 {"layers": 0}, {"dropout": 1.0}])
def test_bad_gnn_options_are_rejected(bad):
    with pytest.raises(ValueError):
        build_model("gnn", make_spec(), **bad)


def test_options_saved_in_checkpoint_rebuild_the_model(tmp_path):
    path = make_graph_dataset().save(tmp_path / "toy.csv")
    options = {"hidden": 8, "layers": 3, "norm": "layer", "edge_features": True,
               "edge_update": True, "aggregation": "sum"}
    result = train(TrainConfig(dataset=path, model="gnn", model_kwargs=options,
                               epochs=2, batch_size=4, device="cpu", output_dir=tmp_path / "run"))
    predictor = Predictor(result["checkpoint"])
    assert predictor.model.edge_update and predictor.model.aggregation == "sum"
    ds = load_dataset(path)
    a, b, c, d = ds.node_start[0], ds.node_stop[0], ds.edge_start[0], ds.edge_stop[0]
    out = predictor.predict(ds.X[a:b], np.stack([ds.edge_src[c:d], ds.edge_dst[c:d]]))
    assert out.shape == (b - a, 1)
