# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Alternative model runtimes and preflight checks.

Each runtime implements the contracts in ``heretic.runtime`` on a different
inference stack. ``mlx`` is opt-in; the Torch/Transformers/PEFT runtime lives
in ``heretic.model`` and remains the default.

This module deliberately avoids top-level imports of optional runtime packages
(such as ``mlx`` or ``mlx_lm``) so preflight validation always produces clear,
actionable errors on platforms without those packages.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import platform
import sys
from typing import Any

from ..config import QuantizationMethod, RuntimeKind, Settings
from ..modifier import Modifier
from ..plugin import load_plugin
from ..scorer import Scorer


def validate_mlx_plugins(settings: Settings) -> None:
    """Verify every configured scorer and modifier supports ``runtime = "mlx"``.

    Runs before model weights are loaded so incompatible plugins fail fast and
    explicitly name the offending plugin.
    """
    incompatible: list[str] = []

    for scorer_config in settings.scorers:
        scorer_cls = load_plugin(name=scorer_config.plugin, base_class=Scorer)
        if RuntimeKind.MLX.value not in scorer_cls.supported_runtimes:
            incompatible.append(
                f"scorer '{scorer_config.plugin}' ({scorer_cls.__name__})"
            )

    for modifier_config in settings.modifiers:
        modifier_cls = load_plugin(name=modifier_config.plugin, base_class=Modifier)
        if RuntimeKind.MLX.value not in modifier_cls.supported_runtimes:
            incompatible.append(
                f"modifier '{modifier_config.plugin}' ({modifier_cls.__name__})"
            )

    if incompatible:
        joined = ", ".join(incompatible)
        raise TypeError(
            f"The following configured plugin(s) are not compatible with "
            f'runtime = "mlx": {joined}. '
            'Remove or replace them, or switch to runtime = "torch".'
        )


def validate_mlx_preflight(settings: Settings) -> dict[str, Any]:
    """Validate platform, MLX dependencies, Metal GPU, settings, and plugins.

    Returns the MLX Metal device info dictionary when all checks pass.
    Never falls back to Torch.
    """
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError(
            'runtime = "mlx" requires macOS on Apple Silicon (arm64); '
            f"detected {sys.platform}/{platform.machine()}. "
            'Heretic does not fall back to Torch automatically; use runtime = "torch" on this machine.'
        )

    if settings.quantization != QuantizationMethod.NONE:
        raise ValueError(
            f'quantization = "{settings.quantization.value}" is only supported on '
            'runtime = "torch". On runtime = "mlx", set quantization = "none" and '
            "pass an explicit pre-quantized MLX checkpoint (for example a 4-bit "
            "mlx-community model or one converted with mlx_lm.convert --quantize)."
        )

    if settings.model_action == "benchmark":
        raise TypeError(
            'model_action = "benchmark" (lm-eval) requires runtime = "torch" and '
            'is not supported on runtime = "mlx".'
        )

    validate_mlx_plugins(settings)

    missing: list[str] = []
    mx: Any = None
    for module_name, dist_name in (("mlx.core", "mlx"), ("mlx_lm", "mlx-lm")):
        try:
            loaded = importlib.import_module(module_name)
            if module_name == "mlx.core":
                mx = loaded
        except ImportError:
            missing.append(dist_name)

    if missing:
        missing_str = ", ".join(missing)
        raise RuntimeError(
            f'runtime = "mlx" requires optional package(s) not installed: {missing_str}. '
            "Install the [mlx] extra on Apple Silicon (Python 3.11+), e.g. "
            '`uv sync --extra mlx` or `pip install "heretic-llm[mlx]"`. '
            "Heretic does not fall back to Torch automatically."
        )

    assert mx is not None
    if not mx.metal.is_available():
        raise RuntimeError(
            'runtime = "mlx" requires Metal GPU access, but mlx.core.metal.is_available() '
            "returned False (for example on a virtualized macOS VM without Metal). "
            'Heretic does not fall back to Torch or CPU automatically; use runtime = "torch" instead.'
        )

    return dict(mx.device_info())


def get_mlx_package_versions() -> dict[str, str]:
    """Return installed versions of MLX packages when available."""
    versions: dict[str, str] = {}
    for dist_name in ("mlx", "mlx-metal", "mlx-lm"):
        try:
            versions[dist_name] = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions
