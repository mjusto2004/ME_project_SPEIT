"""Registre des architectures disponibles pour pipeline/train.py.

Copier ce fichier dans pipeline/models/__init__.py.
"""

from .mlp import MLP
from .cnn import CNN

MODEL_REGISTRY = {
    "mlp": MLP,
    "cnn": CNN,
}


