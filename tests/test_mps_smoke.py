# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from heretic.backends import (
    MpsBackend,
    accumulate_residual_sum,
    lowrank_svd,
)

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS is not available",
)


def test_mps_generation_residuals_and_lowrank_svd() -> None:
    torch.manual_seed(0)

    config = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
    )
    model = LlamaForCausalLM(config).to("mps").eval()  # ty:ignore[invalid-argument-type]

    input_ids = torch.randint(0, config.vocab_size, (2, 8), device="mps")
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=2,
            output_hidden_states=True,
            return_dict_in_generate=True,
            use_cache=False,
        )

    assert generated.sequences.shape == (2, 10)
    assert generated.hidden_states is not None

    # Mirrors Model.get_residuals() with offload_outputs_to_cpu=false: the
    # hidden states stay on MPS and the float64 sum must move them itself.
    hidden_states = generated.hidden_states[0]
    residuals = torch.stack(
        [layer_hidden_states[:, -1, :] for layer_hidden_states in hidden_states],
        dim=1,
    ).to(torch.float32)
    assert residuals.device.type == "mps"

    residual_sum = accumulate_residual_sum(residuals, MpsBackend())
    assert residual_sum.device.type == "cpu"
    assert residual_sum.dtype == torch.float64

    # Mirrors the SVD used by row_normalization="full": normalize rows then
    # compute a low-rank approximation on the backend-preferred device.
    weight = model.model.layers[0].self_attn.o_proj.weight.detach().float()
    row_norms = torch.linalg.vector_norm(weight, dim=1, keepdim=True)
    normalized = torch.nn.functional.normalize(weight, p=2, dim=1)
    assert row_norms.device.type == "mps"

    U, S, V = lowrank_svd(
        normalized,
        q=6,
        niter=4,
        seed=123,
        backend=MpsBackend(),
    )
    assert U.device.type == "mps"
    assert S.device.type == "mps"
    assert V.device.type == "mps"
    assert U.shape == (weight.shape[0], 6)
    assert V.shape == (weight.shape[1], 6)
