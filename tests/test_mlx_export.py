# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Phase 6 (MLX GPU): runtime protocol compliance, settings binding, and MLX-LM export reload.

Skipped automatically when mlx/mlx-lm are not installed or Metal GPU is unavailable.
"""

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
if not mx.metal.is_available():
    pytest.skip("MLX Metal GPU is not available", allow_module_level=True)

from mlx import nn
from mlx_fixtures import PROMPTS, build_tiny_qwen2
from mlx_lm import load
from mlx_lm.convert import convert

from heretic.config import InitOnlySettings, RuntimeKind
from heretic.runtime import ModelRuntime, ModifierRuntime
from heretic.runtimes.mlx import MlxModel


@pytest.fixture(scope="module")
def paths(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return build_tiny_qwen2(tmp_path_factory)


@pytest.fixture(scope="module")
def quantized_checkpoint(
    paths: tuple[Path, Path], tmp_path_factory: pytest.TempPathFactory
) -> Path:
    dest = tmp_path_factory.mktemp("tiny-qwen2-q4") / "mlx"
    convert(
        str(paths[0]),
        str(dest),
        quantize=True,
        q_group_size=32,
        q_bits=4,
    )
    return dest


def test_mlx_model_implements_runtime_protocols_and_tracks_live_settings(
    paths: tuple[Path, Path],
) -> None:
    settings = InitOnlySettings(
        model=str(paths[1]),
        runtime=RuntimeKind.MLX,
        batch_size=1,
        max_response_length=4,
        response_prefix=None,
    )
    model = MlxModel.from_settings(settings)

    assert isinstance(model, ModelRuntime)
    assert isinstance(model, ModifierRuntime)

    def current_values(m: MlxModel) -> tuple[int, str | None]:
        return m.batch_size, m.response_prefix

    assert current_values(model) == (1, None)

    # Mutating settings (as main.py does after batch-size / prefix detection) propagates live.
    settings.batch_size = 3
    settings.response_prefix = "OK "
    assert current_values(model) == (3, "OK ")
    assert model.reset_model() is True


def test_reset_follows_checkpoint_and_revision_changes(
    paths: tuple[Path, Path], quantized_checkpoint: Path
) -> None:
    settings = InitOnlySettings(model=str(paths[1]), runtime=RuntimeKind.MLX)
    model = MlxModel.from_settings(settings)
    model.apply_lora(1)
    settings.model = str(quantized_checkpoint)
    assert model.reset_model() is False
    assert model.is_quantized
    projection = model.get_layer_modules(0)["attn.o_proj"][0]
    assert isinstance(projection, nn.QuantizedLinear)

    model.apply_lora(4)
    assert model.reset_model() is True
    previous = model.model
    settings.model_commit = "a" * 40
    assert model.reset_model() is False
    assert model.model is not previous
    assert model.reset_model() is True


def test_adapter_and_merged_export_reload_in_mlx_lm_float32(
    paths: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    model = MlxModel(str(paths[1]), batch_size=2, max_response_length=3)
    base_logits = model.get_logits(PROMPTS)
    model.apply_lora(4)
    gen = torch.Generator().manual_seed(7)
    direction = F.normalize(torch.randn(64, generator=gen), dim=0)
    model.abliterate_projection(
        layer_index=0,
        component="attn.o_proj",
        module_index=0,
        direction=direction,
        weight=0.6,
        row_normalization="full",
        seed=12345,
    )
    before = model.get_logits(PROMPTS)
    assert not torch.allclose(before, base_logits, atol=1e-4)

    # 1. Official mlx_lm.load(checkpoint, adapter_path=...) must reload adapter cleanly.
    adapter_dir = tmp_path / "adapter"
    model.save_adapter(str(adapter_dir))
    loaded_ad = load(str(paths[1]), adapter_path=str(adapter_dir))
    re_ad = MlxModel(str(paths[1]), batch_size=2, max_response_length=3)
    re_ad.model = loaded_ad[0]
    assert torch.allclose(re_ad.get_logits(PROMPTS), before, atol=1e-5)

    # 2. Merged export writes mlx-format safetensors + index and honors max_shard_size.
    merged_dir = tmp_path / "merged_sharded"
    model.save_merged(str(merged_dir), max_shard_size="100KB")

    index_file = merged_dir / "model.safetensors.index.json"
    assert index_file.is_file()
    index_data = json.loads(index_file.read_text())
    shard_names = sorted(set(index_data["weight_map"].values()))
    assert len(shard_names) > 1
    for shard_name in shard_names:
        with safe_open(str(merged_dir / shard_name), framework="numpy") as sf:
            assert sf.metadata() == {"format": "mlx"}

    loaded_mg = load(str(merged_dir))
    re_mg = MlxModel(str(merged_dir), batch_size=2, max_response_length=3)
    re_mg.model = loaded_mg[0]
    assert torch.allclose(re_mg.get_logits(PROMPTS), before, atol=1e-4)


def test_quantized_4bit_adapter_and_merged_export_preserve_quantization(
    quantized_checkpoint: Path,
    tmp_path: Path,
) -> None:
    model = MlxModel(str(quantized_checkpoint), batch_size=2, max_response_length=3)
    assert model.is_quantized is True
    assert model.quantization_config == {
        "group_size": 32,
        "bits": 4,
        "mode": "affine",
    }
    meta = model.checkpoint_metadata()
    assert meta["quantization"] == {"group_size": 32, "bits": 4, "mode": "affine"}

    base_logits = model.get_logits(PROMPTS)
    gen = torch.Generator().manual_seed(7)
    direction = F.normalize(torch.randn(64, generator=gen), dim=0)

    # The next trial changes rank and skips the previously modified MLP.
    model.apply_lora(1)
    model.abliterate_projection(
        layer_index=0,
        component="mlp.down_proj",
        module_index=0,
        direction=direction,
        weight=0.8,
        row_normalization="pre",
        seed=12345,
    )
    assert not torch.equal(model.get_logits(PROMPTS), base_logits)
    assert model.reset_model() is True
    assert torch.equal(model.get_logits(PROMPTS), base_logits)

    model.apply_lora(4)
    mlp = model.get_layer_modules(0)["mlp.down_proj"][0]
    assert mlp.lora_a.shape[-1] == mlp.lora_b.shape[0] == 4
    model.abliterate_projection(
        layer_index=0,
        component="attn.o_proj",
        module_index=0,
        direction=direction,
        weight=0.8,
        row_normalization="full",
        seed=12345,
    )
    modified_logits = model.get_logits(PROMPTS)
    assert not torch.allclose(modified_logits, base_logits, atol=1e-4)

    # 1. Adapter export reloads via mlx_lm.load(..., adapter_path=...) with exact parity.
    adapter_dir = tmp_path / "q4_adapter"
    model.save_adapter(str(adapter_dir))
    loaded_ad = load(str(quantized_checkpoint), adapter_path=str(adapter_dir))
    probe_ad = MlxModel(str(quantized_checkpoint), batch_size=2, max_response_length=3)
    probe_ad.model = loaded_ad[0]
    assert torch.allclose(probe_ad.get_logits(PROMPTS), modified_logits, atol=1e-4)

    # 2. Merged export keeps weights 4-bit quantized and reloads natively in mlx_lm.load.
    merged_dir = tmp_path / "q4_merged"
    model.save_merged(str(merged_dir))

    loaded_mg = load(str(merged_dir), return_config=True)
    assert len(loaded_mg) == 3
    reloaded_mg, reloaded_cfg = loaded_mg[0], loaded_mg[2]
    assert reloaded_cfg["quantization"] == {
        "group_size": 32,
        "bits": 4,
        "mode": "affine",
    }
    o_proj = reloaded_mg.model.layers[0].self_attn.o_proj
    assert isinstance(o_proj, nn.QuantizedLinear)
    assert o_proj.bits == 4
    assert o_proj.group_size == 32

    probe_mg = MlxModel(str(merged_dir), batch_size=2, max_response_length=3)
    merged_logits = probe_mg.get_logits(PROMPTS)
    assert torch.isfinite(merged_logits).all()
    assert not torch.allclose(merged_logits, base_logits, atol=1e-4)

    # Fusing changed the quantized base; clearing factors cannot undo it.
    assert model.reset_model() is False
    assert torch.equal(model.get_logits(PROMPTS), base_logits)
    model.apply_lora(4)
    assert model.reset_model() is True
