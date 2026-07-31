"""VIBANN: uncertainty-aware inverse design for metallic glasses.

The package is intentionally import-safe: importing :mod:`VIBANN` never reads a
dataset, trains a model, or writes an artifact.  Use the six functional modules
(`data`, `model`, `training`, `uncertainty`, `inverse_design`, and `evaluation`)
directly, or run the command-line entry point in :mod:`VIBANN.cli`.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
