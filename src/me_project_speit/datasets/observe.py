import numpy as np
from EasyFEA import Models, Simulations, PyVista

import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ajoute src/ au chemin
from me_project_speit.simulations import CubeSimulation, config

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "new_ranges"

# Chemins relatifs au dossier data/new_ranges (marche sur toutes les machines).
# Laisser vide pour prendre automatiquement le dataset le plus récent.
CSV_PATHS = [
    # DATA_DIR / "dataset_20261114_180338_360.csv",
    # DATA_DIR / "dataset_20261114_180558_100.csv",
    # DATA_DIR / "dataset_20261114_180637_720.csv",
]

SAMPLE_IDS = [4, 16, 25]  # tu choisis les échantillons que tu veux ici
# -----------------------------------------------------------------------------

if not CSV_PATHS:
    CSV_PATHS = [max(DATA_DIR.glob("dataset_*.csv"))]  # le dataset le plus récent

mesh, _ = CubeSimulation.build_mesh()
simu = Simulations.Thermal(
    mesh, Models.Thermal(k=config.CONDUCTIVITY, c=config.CP, thickness=1)
)

for csv_path in CSV_PATHS:
    csv_path = Path(csv_path)
    meta_path = csv_path.with_suffix(".json")
    data = np.loadtxt(csv_path, delimiter=",")
    X, Y = data[:, :3], data[:, 3:]
    assert Y.shape[1] == mesh.Nn, f"{csv_path} : {Y.shape[1]} sorties, attendu {mesh.Nn}"

    print(f"\n{csv_path.name}")
    if meta_path.exists():
        print(f"  plages : {json.loads(meta_path.read_text())['input_ranges']}")
    print(f"  {len(data)} échantillons, {Y.shape[1]} nœuds")

    clim = (Y.min(), Y.max())  # vraie plage de températures du dataset
    for i in SAMPLE_IDS:
        print(f"  [{i}] T0={X[i, 0]:.1f} K  Phi0={X[i, 1]:.0f} W/m²  h={X[i, 2]:.1f} W/m²K  "
              f"T dans [{Y[i].min():.1f}, {Y[i].max():.1f}] °C")
        title = f"T0 = {X[i, 0]:.1f} K   P = {X[i, 1]:.0f} W/m²   h = {X[i, 2]:.1f} W/m²K"
        PyVista.Plot(
            simu,
            Y[i],
            plotMesh=True,
            nodeValues=True,
            clim=clim,
            colorbarTitle="Température (°C)",
            title=title,
        ).show()
