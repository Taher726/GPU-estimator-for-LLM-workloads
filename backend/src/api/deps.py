"""Catalog singletons for the API layer.

The model and GPU loaders import their catalogs once at module import time;
importing those modules here gives every request the same in-memory dicts
without re-reading the JSON files.
"""
from __future__ import annotations

from src.data.gpus.gpus import GPUS
from src.data.models.models import MODELS

__all__ = ["GPUS", "MODELS"]
