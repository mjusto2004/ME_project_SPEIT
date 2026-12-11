"""Report experiment: coordinate MLP learning curve (90 / 180 / 360 / 720 simulations).

The pointwise tables are the first n simulations of the field dataset, written one row per
node with the node coordinates of ``cube_pointwise_360``, so no new simulation is run.
All sizes are scored on the same 100 independent simulations. Runs on a GPU.

Usage (from the repository root): python report/scripts/exp_coord_curve.py
"""
import json
from pathlib import Path

import numpy as np
import torch

from me_project_speit.evaluation import evaluate
from me_project_speit.training import TrainConfig, train

DATA, RUNS, OUT = Path("data/report"), Path("runs/report"), Path("report/results")


def main():
    field = np.loadtxt(DATA / "cube_train_all720.csv", delimiter=",")
    ref = np.loadtxt(DATA / "cube_pointwise_360.csv", delimiter=",", dtype=str)
    coords = ref[:560, 3:6].astype(float)
    spec = json.loads((DATA / "cube_pointwise_360.json").read_text())

    def rows(n):
        f = field[:n]
        return np.hstack([np.repeat(f[:, :3], 560, axis=0), np.tile(coords, (n, 1)), f[:, 3:].reshape(-1, 1)])

    # the rebuilt 360-sim table must equal the one the existing run was trained on
    assert np.allclose(rows(360), ref.astype(float), rtol=0, atol=1e-6)
    print("rebuilt 360 dataset matches the original", flush=True)

    results = []
    for n in (90, 180, 360, 720):
        csv = DATA / f"cube_pointwise_{n}.csv"
        if not csv.exists():
            np.savetxt(csv, rows(n), delimiter=",", fmt="%.10g")
            csv.with_suffix(".json").write_text(json.dumps({**spec, "name": csv.stem}, indent=2))
        run = RUNS / f"cube_coord_mlp_{n}"
        if not (run / "best_model.pt").exists():
            train(TrainConfig(dataset=csv, model="coord_mlp", epochs=300, patience=300, scheduler="cosine",
                              warmup=5, batch_size=4096, output_dir=run, device="cuda",
                              model_kwargs={"hidden": [256, 256, 256, 256]}))
        ev = evaluate(run, DATA / "cube_pointwise_independent_100.csv")
        ev.to_csv(OUT / f"{run.name}_independent.csv")
        m = ev.metrics()
        ck = torch.load(run / "best_model.pt", map_location="cpu", weights_only=True)
        v = np.loadtxt(OUT / f"{run.name}_independent.csv", delimiter=",", skiprows=1, usecols=5)
        results.append({"model": "coord_mlp", "n": n, **m})
        print(f"RESULT n={n} mean={m['sim_MAE']:.4f} CI={m['sim_MAE_lo']:.4f}-{m['sim_MAE_hi']:.4f} "
              f"median={np.median(v):.4f} p95={np.percentile(v, 95):.4f} best_epoch={ck['epoch']}", flush=True)
        (OUT / "cube_coord_curve.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
