"""The `transolver` model (physics attention). No EasyFEA needed."""

import numpy as np
import pytest
import torch

from me_project_speit.cli import main
from me_project_speit.datasets import DatasetSpec
from me_project_speit.evaluation import evaluate
from me_project_speit.inference import Predictor
from me_project_speit.models import build_model, compatible_models
from me_project_speit.training import TrainConfig, train

from test_gno import NAMES, batch_of, make_dataset, make_spec

SMALL = {"hidden": 16, "layers": 2, "heads": 4, "slices": 8}


def test_shape_and_res_ignored():
    ds = make_dataset()
    model = build_model("transolver", ds.spec, **SMALL).eval()
    x, edges = (torch.as_tensor(a) for a in batch_of(ds, [0, 6]))
    out = model(x, edges)
    assert out.shape == (len(x), 1) and torch.isfinite(out).all()
    assert model.ignored_inputs == ["res"]
    changed = x.clone()
    changed[:, NAMES.index("res")] += 50.0
    assert torch.equal(out, model(changed, edges))


def test_simulations_of_a_batch_do_not_interact():
    ds = make_dataset()
    torch.manual_seed(0)
    model = build_model("transolver", ds.spec, **SMALL).eval()
    alone = model(*(torch.as_tensor(a) for a in batch_of(ds, [2])))
    x, edges = (torch.as_tensor(a) for a in batch_of(ds, [5, 2, 7]))
    n5 = ds.node_stop[5] - ds.node_start[5]
    together = model(x, edges)[n5 : n5 + len(alone)]
    torch.testing.assert_close(together, alone, rtol=1e-5, atol=1e-5)


def test_compatible_with_graphs_only():
    assert "transolver" in compatible_models(make_spec())
    field = DatasetSpec("f", ["T0", "Phi0", "h"], 560, mesh_id="cube_560")
    assert "transolver" not in compatible_models(field)


def test_hidden_must_be_multiple_of_heads():
    with pytest.raises(ValueError, match="multiple of heads"):
        build_model("transolver", make_spec(), hidden=10, heads=4)


def test_train_and_evaluate(tmp_path):
    path = make_dataset().save(tmp_path / "toy.csv")
    result = train(TrainConfig(
        dataset=path, model="transolver", model_kwargs=SMALL,
        epochs=3, batch_size=4, device="cpu", output_dir=tmp_path / "run",
    ))
    assert np.isfinite(result["test_mae"])
    ev = evaluate(tmp_path / "run", path)
    assert np.isfinite(ev.metrics()["sim_MAE"])
    ds = make_dataset()
    x, edges = batch_of(ds, [0])
    assert Predictor(result["checkpoint"]).predict(x, edges).shape == (len(x), 1)


def test_train_cli_options(tmp_path):
    path = make_dataset().save(tmp_path / "toy.csv")
    main(["train", "--dataset", str(path), "--model", "transolver", "--hidden", "16", "--layers", "1",
          "--heads", "4", "--slices", "16", "--mlp-ratio", "1", "--dropout", "0.1", "--weight-decay", "1e-5",
          "--epochs", "1", "--device", "cpu", "--output-dir", str(tmp_path / "run")])
    ckpt = torch.load(tmp_path / "run" / "best_model.pt", weights_only=True)
    assert ckpt["model_kwargs"] == {"hidden": 16, "layers": 1, "heads": 4, "slices": 16,
                                    "mlp_ratio": 1, "dropout": 0.1}
