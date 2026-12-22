# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import importlib.metadata
import json
import os
import platform
import re
import sys
from dataclasses import dataclass
from typing import Any

import cpuinfo
from psutil import virtual_memory

from .backends import drivers, get_backend


def empty_cache():
    """Clears the backend cache (and MLX Metal cache if loaded) and collects garbage."""

    get_backend().empty_cache()
    mlx_core = sys.modules.get("mlx.core")
    if mlx_core is not None and hasattr(mlx_core, "clear_cache"):
        mlx_core.clear_cache()


def get_nvidia_driver_version() -> str | None:
    """Gets the NVIDIA driver version using nvidia-smi."""

    return drivers.get_nvidia_driver_version()


def get_amdgpu_driver_version() -> str | None:
    """Gets the AMD GPU (ROCm) driver and suite version info."""

    return drivers.get_amdgpu_driver_version()


def get_xpu_driver_version() -> str | None:
    """Gets the Intel XPU driver version."""

    return drivers.get_xpu_driver_version()


def get_npu_driver_version() -> str | None:
    """Gets the Huawei NPU driver version."""

    return drivers.get_npu_driver_version()


def get_mps_driver_version() -> str | None:
    """Gets the Apple Silicon (MPS) driver version via macOS version."""

    return drivers.get_mps_driver_version()


@dataclass
class HereticVersionInfo:
    """Detailed information about the heretic-llm installation."""

    version: str
    origin: str | None
    is_standard_pypi: bool
    metadata: dict[str, Any]


def get_heretic_version_info() -> HereticVersionInfo:
    """Detects version and installation source (PyPI, Git, Local) of heretic-llm."""

    package_name = "heretic-llm"
    origin_metadata: dict[str, Any] = {"type": "unknown"}
    # This package must be installed for this code to run.
    distribution = importlib.metadata.distribution(package_name)

    base_version = distribution.version.lstrip("v")

    try:
        direct_url_content = distribution.read_text("direct_url.json")
    except Exception:
        direct_url_content = None

    if not direct_url_content:
        # Standard PyPI installation.
        origin_metadata["type"] = "pypi"

        return HereticVersionInfo(
            version=base_version,
            origin="PyPI",
            is_standard_pypi=True,
            metadata=origin_metadata,
        )

    data = json.loads(direct_url_content)

    # Check for Git source.
    if "vcs_info" in data and data["vcs_info"].get("vcs") == "git":
        vcs_info = data["vcs_info"]
        commit_hash = vcs_info.get("commit_id", "unknown")
        repo_url = data.get("url", "unknown_repo")
        requested_revision = vcs_info.get("requested_revision")

        if requested_revision:
            origin_str = (
                f"Git ({repo_url}@{requested_revision} - commit: {commit_hash})"
            )
        else:
            origin_str = f"Git ({repo_url} @ {commit_hash})"

        origin_metadata.update(
            {
                "type": "git",
                "url": repo_url,
                "commit_hash": commit_hash,
                "requested_revision": requested_revision,
            }
        )

        return HereticVersionInfo(
            version=base_version,
            origin=origin_str,
            is_standard_pypi=False,
            metadata=origin_metadata,
        )

    # Check for local file/wheel directory.
    if "url" in data and data["url"].startswith("file://"):
        origin_metadata["type"] = "local"

        return HereticVersionInfo(
            version=base_version,
            origin="Local",
            is_standard_pypi=False,
            metadata=origin_metadata,
        )

    return HereticVersionInfo(
        version=base_version,
        origin=None,
        is_standard_pypi=False,
        metadata=origin_metadata,
    )


def get_accelerator_info_dict() -> dict[str, Any]:
    """Retrieves raw accelerator info via the active backend."""

    info = get_backend().describe()

    # Preserve the historical CPU-only shape ({"type": None}) used by
    # reproduce metadata.
    if info.type is None:
        return {"type": None}

    return info.to_dict()


def get_accelerator_info(include_warnings: bool = True) -> str:
    """Convenience wrapper for hardware detection and console-friendly formatting."""

    info = get_accelerator_info_dict()

    if info["type"] is None:
        suffix = " Operations will be slow." if include_warnings else ""
        return (
            f"[bold yellow]No GPU or other accelerator detected.{suffix}[/]\n".strip()
        )

    devices = info["devices"]
    count = len(devices)
    total_vram = sum(d.get("vram_gb", 0) for d in devices)

    vram_suffix = f" ({total_vram:.2f} GB total VRAM)" if total_vram > 0 else ""
    report = f"Detected [bold]{count or 1}[/] {info['type']} device(s){vram_suffix}\n"

    if info.get("api_name") and info.get("api_version"):
        report += f"{info['api_name']}: [bold]{info['api_version']}[/]\n"

    driver = info.get("driver_version") or "Unknown"
    report += f"Driver Version: [bold]{driver}[/]\n"

    for i, dev in enumerate(devices):
        vram = f" ({dev['vram_gb']:.2f} GB)" if dev.get("vram_gb") else ""
        report += f"* {info['type']} {i}: [bold]{dev['name']}[/]{vram}\n"

    if info["type"] == "MPS":
        if total_vram > 0:
            report += f"Metal recommended working set: [bold]{total_vram:.2f} GB[/]\n"

        total_ram_gb = virtual_memory().total / (1024**3)
        if total_ram_gb <= 16:
            report += (
                '[yellow]Tip: use quantization = "bnb_4bit" for models above '
                "~4B on this Mac.[/]\n"
            )

    return report.strip()


def get_cpu_info_dict() -> dict[str, str | int | None]:
    """Gets granular CPU identifiers using the py-cpuinfo library."""

    info = cpuinfo.get_cpu_info()

    return {
        "brand": info.get("brand_raw"),
        "vendor": info.get("vendor_id_raw"),
        "family": info.get("family"),
        "model": info.get("model"),
        "stepping": info.get("stepping"),
    }


def get_cpu_info() -> str:
    """Gets the CPU brand name."""

    info = get_cpu_info_dict()
    parts = []
    parts.append(
        f"Family {info['family']}, Model {info['model']}, Stepping {info['stepping']}"
    )

    details = f" ({'; '.join(parts)})" if parts else ""
    brand = info["brand"] or "Unknown CPU"
    return f"{brand}{details}"


def get_python_env_info_dict() -> dict[str, str]:
    implementation = platform.python_implementation()
    compiler = platform.python_compiler()

    # Check for Conda.
    if "CONDA_PREFIX" in os.environ:
        env_type = "Conda"
    # Check for Virtualenv/Venv.
    elif hasattr(sys, "base_prefix") and sys.base_prefix != sys.prefix:
        env_type = "Virtualenv/Venv"
    else:
        env_type = "System"

    return {
        "version": platform.python_version(),
        "implementation": implementation,
        "compiler": compiler,
        "environment": env_type,
    }


def get_python_env_info() -> str:
    """Detects the type of Python environment (Conda, Venv, etc.) and build info."""

    info = get_python_env_info_dict()
    return f"{info['version']} ({info['implementation']}, {info['compiler']}) [{info['environment']}]"


def get_package_version(name: str) -> str:
    """Gets the installed version of a package, stripping local suffixes like +cu128."""

    # Normalize name: pip considers hyphens and underscores equivalent.
    normalized_name = name.lower().replace("_", "-")
    version_str = importlib.metadata.version(normalized_name)
    return version_str.split("+")[0] if "+" in version_str else version_str


def get_requirements_dict(include_mlx: bool = False) -> dict[str, str]:
    """Recursively finds all direct and transitive dependencies of heretic-llm and core libraries."""

    packages_to_check = ["heretic-llm", "torch", "torchaudio", "torchvision"]
    mlx_packages = ("mlx", "mlx-metal", "mlx-lm")
    visited: set[str] = set()
    if include_mlx:
        packages_to_check.extend(mlx_packages)
    else:
        # MLX is installed on Apple Silicon but is not part of a Torch run.
        # Skip its dependency tree, not just its entries in requirements.txt.
        visited.update(mlx_packages)
    required_packages = set()

    while packages_to_check:
        package = packages_to_check.pop(0)
        # Normalize name: pip considers hyphens and underscores equivalent.
        normalized_package = package.lower().replace("_", "-")
        if normalized_package in visited:
            continue
        visited.add(normalized_package)

        try:
            distribution = importlib.metadata.distribution(normalized_package)
            required_packages.add(normalized_package)
            if distribution.requires:
                for requirement in distribution.requires:
                    # Requirements can include environment markers like '; extra == "hf"'
                    # or version constraints. We should ignore optional 'extra' dependencies
                    # to keep the reproduction environment clean and relevant.
                    if ";" in requirement and "extra ==" in requirement:
                        continue

                    # We just want the base package name.
                    match = re.match(r"^([a-zA-Z0-9_\-]+)", requirement)
                    if match:
                        dep_name = match.group(0).lower().replace("_", "-")
                        if dep_name not in visited:
                            packages_to_check.append(dep_name)
        except importlib.metadata.PackageNotFoundError:
            # If a package is listed as a dependency but not installed, we skip it.
            continue

    required_packages_sorted = sorted(required_packages)

    # Lookup versions for all discovered packages.
    dependencies = {}
    version_info = get_heretic_version_info()

    for package in required_packages_sorted:
        # If heretic-llm was installed from source (Git/Local), exclude it
        # from requirements.txt to prevent pip from downloading an unrelated
        # version from PyPI during reproduction.
        if package == "heretic-llm" and not version_info.is_standard_pypi:
            continue

        dependencies[package] = get_package_version(package)

    return dependencies
