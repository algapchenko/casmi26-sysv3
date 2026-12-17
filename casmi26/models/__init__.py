"""Forward MS/MS prediction. PyTorch is optional for the rest of the repository."""

from .batch import collate_from_dicts
from .forward import ForwardModel

__all__ = ["ForwardModel", "collate_from_dicts"]
