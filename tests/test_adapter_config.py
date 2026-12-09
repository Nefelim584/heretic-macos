# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Adapter export reproducibility.

PEFT converts ``LoraConfig.target_modules`` to a ``set`` internally, whose
iteration order is randomized per process. Without a countermeasure,
``adapter_config.json`` differs between runs of an identical export.
"""

import json
import tempfile
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM

from heretic.model import Model


def make_lora_model() -> Model:
    config = AutoConfig.for_model(
        "llama",
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_hidden_layers=2,
        vocab_size=32,
    )
    base_model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)

    # Exercise the real ``apply_lora`` without the heavyweight ``Model.__init__``.
    model = object.__new__(Model)
    model.model = base_model

    model.apply_lora(lora_rank=3)

    return model


def test_target_modules_stay_a_sorted_list() -> None:
    model = make_lora_model()

    target_modules = model.peft_config.target_modules

    assert isinstance(target_modules, list)
    assert target_modules == sorted(target_modules)


def test_saved_adapter_config_is_sorted() -> None:
    model = make_lora_model()

    assert isinstance(model.model, PeftModel)

    with tempfile.TemporaryDirectory() as directory:
        model.model.save_pretrained(directory)
        adapter_config = json.loads(
            (Path(directory) / "adapter_config.json").read_text()
        )

    assert adapter_config["target_modules"] == sorted(adapter_config["target_modules"])
