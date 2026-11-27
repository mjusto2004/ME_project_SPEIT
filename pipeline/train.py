"""Entrainement des modèles du package pipeline/models.

Exécution historique depuis pipeline/ :
    python -u train.py --dataset datasets/data_test.csv --device cuda

Ou depuis la racine du projet :
    python -m pipeline.train --dataset pipeline/datasets/data_test.csv
"""

import argparse
import csv
import inspect
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Fonctionne dans les deux cas : `python train.py` depuis pipeline/
# et `python -m pipeline.train` depuis la racine du projet.
if __package__:
    from .models import MODEL_REGISTRY
else:
    from models import MODEL_REGISTRY


def parse_args():
    parser = argparse.ArgumentParser(
        description="Entrainement d'un modèle sur les simulations EasyFEA."
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--model", choices=sorted(MODEL_REGISTRY), default="mlp",
        help="Nom du modèle déclaré dans models/MODEL_REGISTRY.",
    )
    parser.add_argument("--n-inputs", type=int, default=3)
    parser.add_argument("--n-outputs", type=int, default=560)
    parser.add_argument(
        "--polynomial-degree", type=int, default=None,
        help=(
            "Degré des caractéristiques polynomiales. "
            "Nécessite d'enregistrer le modèle polynomial correspondant "
            "dans MODEL_REGISTRY sous 'polynomial_<nom>'."
        ),
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--output-dir", type=Path, default=None)

    args = parser.parse_args()
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.lr <= 0
        or args.patience < 1
        or args.n_inputs < 1
        or args.n_outputs < 1
    ):
        parser.error("epochs, batch-size, lr, patience, n-inputs et n-outputs doivent être positifs")
    if args.polynomial_degree is not None and args.polynomial_degree < 1:
        parser.error("--polynomial-degree doit être >= 1")
    return args


def make_model(args):
    """Instancie un modèle déclaré dans le registre des modèles."""
    model_key = args.model
    if args.polynomial_degree is not None:
        model_key = f"polynomial_{args.model}"
        if model_key not in MODEL_REGISTRY:
            raise ValueError(
                f"Modèle polynomial '{model_key}' absent de MODEL_REGISTRY. "
                "Ajoute-le dans models/__init__.py ou n'utilise pas --polynomial-degree."
            )

    model_class = MODEL_REGISTRY[model_key]
    params = inspect.signature(model_class).parameters
    kwargs = {}

    # Compatibilité avec les anciens CNN() sans paramètres : dans ce cas,
    # seules les dimensions historiques (3, 560) sont garanties.
    for name, value, default in (
        ("n_inputs", args.n_inputs, 3),
        ("n_outputs", args.n_outputs, 560),
    ):
        if name in params:
            kwargs[name] = value
        elif value != default:
            raise ValueError(
                f"{model_class.__name__} n'accepte pas '{name}', "
                f"mais tu as demandé {name}={value}. "
                "Rends son __init__ paramétrable avant de l'utiliser."
            )

    if args.polynomial_degree is not None:
        if "n" in params:
            kwargs["n"] = args.polynomial_degree
        elif "polynomial_degree" in params:
            kwargs["polynomial_degree"] = args.polynomial_degree
        else:
            raise ValueError(
                f"{model_class.__name__} ne prend pas de degré polynomial en argument."
            )

    return model_class(**kwargs), model_key


def evaluate(model, loader, device, y_std):
    """Calcule MSE normalisée et MAE/RMSE en unités physiques."""
    model.eval()
    sq_norm = 0.0
    abs_real = 0.0
    sq_real = 0.0
    count = 0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            prediction = model(xb)
            if prediction.shape != yb.shape:
                raise ValueError(
                    f"Sortie du modèle {tuple(prediction.shape)} différente "
                    f"de la cible {tuple(yb.shape)}."
                )
            difference = prediction - yb
            real_difference = difference * y_std
            sq_norm += difference.square().sum().item()
            abs_real += real_difference.abs().sum().item()
            sq_real += real_difference.square().sum().item()
            count += yb.numel()

    return sq_norm / count, abs_real / count, math.sqrt(sq_real / count)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Device
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA est indisponible. Demande un GPU via Slurm.")
    device = torch.device(
        "cuda" if (
            args.device == "cuda"
            or (args.device == "auto" and torch.cuda.is_available())
        ) else "cpu"
    )
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Chargement : n_inputs colonnes X suivies de n_outputs colonnes Y.
    data = np.loadtxt(args.dataset, delimiter=",", ndmin=2)
    n_expected = args.n_inputs + args.n_outputs
    if data.shape[1] != n_expected:
        raise ValueError(
            f"Dataset invalide : attendu {n_expected} colonnes "
            f"({args.n_inputs} entrées + {args.n_outputs} sorties), "
            f"reçu {data.shape[1]}."
        )
    if len(data) < 3:
        raise ValueError("Au moins 3 échantillons sont nécessaires.")
    if not np.isfinite(data).all():
        raise ValueError("Le dataset contient des NaN ou des valeurs infinies.")
    if len(data) < 50:
        print("Attention : dataset trop petit pour une évaluation fiable.")

    X = data[:, :args.n_inputs].astype(np.float32)
    Y = data[:, args.n_inputs:args.n_inputs + args.n_outputs].astype(np.float32)

    # Découpage train / validation / test
    n = len(data)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)
    n_test = max(1, round(n * 0.15))
    n_val = max(1, round(n * 0.15))
    test_idx = perm[:n_test]
    val_idx = perm[n_test:n_test + n_val]
    train_idx = perm[n_test + n_val:]

    # Normalisation calculée sur l'entraînement uniquement
    x_mean = X[train_idx].mean(axis=0)
    x_std = X[train_idx].std(axis=0)
    y_mean = Y[train_idx].mean(axis=0)
    y_std = Y[train_idx].std(axis=0)
    x_std = np.where(x_std < 1e-6, 1.0, x_std).astype(np.float32)
    y_std = np.where(y_std < 1e-6, 1.0, y_std).astype(np.float32)
    X_scaled = (X - x_mean) / x_std
    Y_scaled = (Y - y_mean) / y_std

    def make_loader(indices, shuffle):
        dataset = TensorDataset(
            torch.from_numpy(X_scaled[indices]),
            torch.from_numpy(Y_scaled[indices]),
        )
        return DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=shuffle,
            pin_memory=device.type == "cuda",
        )

    train_loader = make_loader(train_idx, True)
    val_loader = make_loader(val_idx, False)
    test_loader = make_loader(test_idx, False)

    # Modèle et optimiseur
    model, model_key = make_model(args)
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    y_std_tensor = torch.as_tensor(y_std, device=device)

    # Répertoire des résultats
    run_dir = args.output_dir or (
        Path(__file__).resolve().parent
        / "runs"
        / f"{args.dataset.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "best_model.pt"

    print(f"Dataset: {args.dataset}")
    print(f"Model: {model_key}")
    print(f"Inputs: {args.n_inputs} | Outputs: {args.n_outputs}")
    print(f"Samples: {n}")
    print(f"Train: {len(train_idx)}")
    print(f"Validation: {len(val_idx)}")
    print(f"Test: {len(test_idx)}")

    # Entraînement
    best_val_mse = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    with (run_dir / "history.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "train_mse_scaled", "val_mse_scaled",
            "val_mae", "val_rmse",
        ])

        for epoch in range(1, args.epochs + 1):
            model.train()
            train_sum = 0.0
            train_elements = 0

            for xb, yb in train_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                optimizer.zero_grad()
                prediction = model(xb)
                if prediction.shape != yb.shape:
                    raise ValueError(
                        f"Sortie du modèle {tuple(prediction.shape)} différente "
                        f"de la cible {tuple(yb.shape)}. "
                        "Pour un véritable RNN/GRU, il faut aussi adapter les "
                        "tenseurs d'entrée à une dimension temporelle."
                    )
                loss = criterion(prediction, yb)
                loss.backward()
                optimizer.step()
                train_sum += loss.item() * yb.numel()
                train_elements += yb.numel()

            train_mse = train_sum / train_elements
            val_mse, val_mae, val_rmse = evaluate(
                model, val_loader, device, y_std_tensor
            )
            if not math.isfinite(val_mse):
                raise RuntimeError("Validation loss non finie.")

            writer.writerow([
                epoch, train_mse, val_mse, val_mae, val_rmse,
            ])
            f.flush()

            if val_mse < best_val_mse:
                best_val_mse = val_mse
                best_epoch = epoch
                epochs_without_improvement = 0
                torch.save({
                    "model_state_dict": {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    },
                    "x_mean": torch.from_numpy(x_mean.copy()),
                    "x_std": torch.from_numpy(x_std.copy()),
                    "y_mean": torch.from_numpy(y_mean.copy()),
                    "y_std": torch.from_numpy(y_std.copy()),
                    "model": args.model,
                    "model_registry_key": model_key,
                    "n_inputs": args.n_inputs,
                    "n_outputs": args.n_outputs,
                    "polynomial_degree": args.polynomial_degree,
                    "dataset": str(args.dataset.resolve()),
                    "seed": args.seed,
                    "train_indices": torch.as_tensor(train_idx.copy()),
                    "val_indices": torch.as_tensor(val_idx.copy()),
                    "test_indices": torch.as_tensor(test_idx.copy()),
                    "epoch": epoch,
                }, checkpoint_path)
            else:
                epochs_without_improvement += 1

            if (
                epoch == 1
                or epoch % 10 == 0
                or epochs_without_improvement >= args.patience
            ):
                print(
                    f"Epoch {epoch:3d} | "
                    f"Train MSE: {train_mse:.5f} | "
                    f"Val MSE: {val_mse:.5f} | "
                    f"Val MAE: {val_mae:.3f}",
                    flush=True,
                )

            if epochs_without_improvement >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    # Évaluation finale du meilleur modèle
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    test_mse, test_mae, test_rmse = evaluate(
        model, test_loader, device, y_std_tensor
    )
    print(f"Best epoch: {best_epoch}")
    print(f"Test MAE: {test_mae:.4f}")
    print(f"Test RMSE: {test_rmse:.4f}")
    print(f"Test normalized MSE: {test_mse:.5f}")
    print(f"Model saved to: {checkpoint_path}")
    print(f"History saved to: {run_dir / 'history.csv'}")


if __name__ == "__main__":
    main()
