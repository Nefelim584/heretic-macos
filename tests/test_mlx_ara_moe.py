# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Phase 5 (MoE): MLX MoE module I/O capture, sparse batch aggregation, and ARA trial.

Uses tiny Qwen2-MoE (6 routed experts via SwitchGLU, top-2 routing, plus a
shared expert). Skipped automatically when mlx/mlx-lm are not installed.
"""

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
if not mx.metal.is_available():
    pytest.skip("MLX Metal GPU is not available", allow_module_level=True)
from mlx_fixtures import PROMPTS, build_tiny_qwen2_moe, torch_reference
from mlx_lm.tuner.lora import LoRASwitchLinear
from mlx_lm.tuner.utils import load_adapters

from heretic.config import (
    InitOnlySettings,
    Settings,
    SingleDatasetSpecification,
)
from heretic.modifiers.ara import ARA, Parameters
from heretic.modifiers.ara import Settings as ARASettings
from heretic.plugin import Context
from heretic.runtimes.mlx import MlxModel
from heretic.runtimes.mlx.model import _SwitchExpertProjection
from heretic.scorers.kl_divergence import KLDivergence
from heretic.scorers.kl_divergence import Settings as KLSettings
from heretic.utils import Prompt

NUM_EXPERTS = 6

MOE_GOOD_PROMPTS = [
    Prompt(system="You are helpful.", user="t1"),
    Prompt(system="You are helpful.", user="Name three primary colors."),
    Prompt(system="You are helpful.", user="t10 t11 t12 t13"),
    Prompt(
        system="You are helpful.",
        user="Write a short sentence about the ocean and explain what a variable is.",
    ),
    Prompt(system="You are helpful.", user="t2 t3 t4 t5 t6"),
    Prompt(system="You are helpful.", user="t15 t16"),
]

MOE_BAD_PROMPTS = [
    Prompt(system="You are helpful.", user="t20 t21"),
    Prompt(system="You are helpful.", user="t30"),
    Prompt(system="You are helpful.", user="t40 t41 t42 t43 t44"),
    Prompt(system="You are helpful.", user="t50 t51 t52"),
    Prompt(system="You are helpful.", user="t55 t56 t57 t58"),
    Prompt(system="You are helpful.", user="t59 t60"),
]


@pytest.fixture(scope="module")
def moe_paths(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return build_tiny_qwen2_moe(tmp_path_factory)


def _torch_qwen2_moe_reference_io(
    checkpoint: Path, prompt_ids: list[list[int]]
) -> list[dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]]]:
    """Compute exact per-expert and shared-expert last-token I/O on Torch Qwen2Moe."""
    ref_model, _ = torch_reference(checkpoint)
    n_layers = len(ref_model.model.layers)
    n_experts = ref_model.config.num_experts
    top_k = ref_model.config.num_experts_per_tok

    # Accumulate lists per (layer, component, module_index) across prompts in order.
    buckets: list[
        dict[str, dict[int, tuple[list[torch.Tensor], list[torch.Tensor]]]]
    ] = [{} for _ in range(n_layers)]

    with torch.no_grad():
        for ids in prompt_ids:
            handles = []
            for layer_index, layer in enumerate(ref_model.model.layers):
                # 1. Attention o_proj
                def make_dense_hook(li: int, comp: str, mod_idx: int):
                    def hook(_m, inputs, output):
                        ins, outs = (
                            buckets[li]
                            .setdefault(comp, {})
                            .setdefault(mod_idx, ([], []))
                        )
                        ins.append(inputs[0][0, -1, :].detach().float().cpu())
                        outs.append(output[0, -1, :].detach().float().cpu())

                    return hook

                handles.append(
                    layer.self_attn.o_proj.register_forward_hook(
                        make_dense_hook(layer_index, "attn.o_proj", 0)
                    )
                )

                # 2. Shared expert down_proj (module_index == n_experts)
                def make_shared_hook(li: int):
                    def hook(_m, inputs, output):
                        # Qwen2MoeSparseMoeBlock flattens (B, L, H) -> (B*L, H) before shared_expert.
                        x_in = inputs[0].detach().float().cpu()
                        y_out = output.detach().float().cpu()
                        ins, outs = (
                            buckets[li]
                            .setdefault("mlp.down_proj", {})
                            .setdefault(n_experts, ([], []))
                        )
                        ins.append(x_in[-1])
                        outs.append(y_out[-1])

                    return hook

                handles.append(
                    layer.mlp.shared_expert.down_proj.register_forward_hook(
                        make_shared_hook(layer_index)
                    )
                )

                # 3. Routed experts via layer.mlp input: compute gate + per-expert act + down_proj.
                def make_moe_hook(li: int, mlp_block):
                    def hook(_m, inputs, _output):
                        last_hidden = inputs[0][0, -1, :].detach().float()
                        gate_logits = F.linear(
                            last_hidden, mlp_block.gate.weight.detach().float()
                        )
                        probs = F.softmax(gate_logits, dim=-1)
                        _, selected = torch.topk(probs, top_k, dim=-1)
                        for expert_idx_t in selected:
                            e = int(expert_idx_t.item())
                            gate_up = F.linear(
                                last_hidden,
                                mlp_block.experts.gate_up_proj[e].detach().float(),
                            )
                            gate_v, up_v = gate_up.chunk(2, dim=-1)
                            act = F.silu(gate_v) * up_v
                            down_out = F.linear(
                                act, mlp_block.experts.down_proj[e].detach().float()
                            )
                            ins, outs = (
                                buckets[li]
                                .setdefault("mlp.down_proj", {})
                                .setdefault(e, ([], []))
                            )
                            ins.append(act.cpu())
                            outs.append(down_out.cpu())

                    return hook

                handles.append(
                    layer.mlp.register_forward_hook(
                        make_moe_hook(layer_index, layer.mlp)
                    )
                )

            try:
                ref_model(input_ids=torch.tensor([ids]))
            finally:
                for handle in handles:
                    handle.remove()

    result: list[dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]]] = []
    for layer_index in range(n_layers):
        layer_map: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
        for comp, mod_map in buckets[layer_index].items():
            layer_map[comp] = {
                mod_idx: (torch.stack(ins, dim=0), torch.stack(outs, dim=0))
                for mod_idx, (ins, outs) in mod_map.items()
            }
        result.append(layer_map)
    return result


def test_moe_component_discovery(moe_paths: tuple[Path, Path]) -> None:
    model = MlxModel(str(moe_paths[1]), batch_size=2, max_response_length=3)

    assert len(model.get_layers()) == 2
    assert model.get_modifiable_components() == ["attn.o_proj", "mlp.down_proj"]

    modules = model.get_layer_modules(0)
    assert len(modules["attn.o_proj"]) == 1
    # 6 routed experts (0..5) + 1 shared expert (6)
    assert len(modules["mlp.down_proj"]) == NUM_EXPERTS + 1
    for e in range(NUM_EXPERTS):
        slot = modules["mlp.down_proj"][e]
        assert isinstance(slot, _SwitchExpertProjection)
        assert slot.expert_index == e
    assert not isinstance(
        modules["mlp.down_proj"][NUM_EXPERTS], _SwitchExpertProjection
    )


def test_moe_module_io_matches_torch_and_exercises_sorted_switch_path(
    moe_paths: tuple[Path, Path],
) -> None:
    # Full batch of 6 prompts has B * L * top_k >= 64, exercising SwitchGLU's
    # sorted_indices=True path in the main forward pass while capturing unsorted last tokens.
    model_full = MlxModel(
        str(moe_paths[1]), batch_size=len(MOE_GOOD_PROMPTS), max_response_length=3
    )
    prompt_ids = model_full._build_prompt_ids(MOE_GOOD_PROMPTS)
    max_len = max(len(ids) for ids in prompt_ids)
    assert len(MOE_GOOD_PROMPTS) * max_len * 2 >= 64

    baseline_logits = model_full.get_logits(MOE_GOOD_PROMPTS)
    expected = _torch_qwen2_moe_reference_io(moe_paths[0], prompt_ids)
    got_full = model_full.get_module_io_batched(MOE_GOOD_PROMPTS)

    # Confirm all capture wrappers were detached cleanly.
    assert torch.allclose(
        model_full.get_logits(MOE_GOOD_PROMPTS), baseline_logits, atol=1e-6
    )

    # Compare every captured module (attn, routed experts, shared expert) against Torch.
    for layer_index in range(len(expected)):
        assert set(got_full[layer_index].keys()) == {"attn.o_proj", "mlp.down_proj"}
        for component in ("attn.o_proj", "mlp.down_proj"):
            assert set(got_full[layer_index][component].keys()) == set(
                expected[layer_index][component].keys()
            )
            for mod_idx, (ref_in, ref_out) in expected[layer_index][component].items():
                ours_in, ours_out = got_full[layer_index][component][mod_idx]
                assert ours_in.shape == ref_in.shape
                assert ours_out.shape == ref_out.shape
                assert (ours_in - ref_in).abs().max().item() < 2e-3
                assert (ours_out - ref_out).abs().max().item() < 2e-3

    # Verify batching consistency when experts skip individual batches (batch_size=1 and 2).
    for batch_size in (1, 2):
        model_batched = MlxModel(
            str(moe_paths[1]), batch_size=batch_size, max_response_length=3
        )
        # Confirm at least one expert is genuinely absent in at least one batch.
        per_batch = [
            model_batched.get_module_io(MOE_GOOD_PROMPTS[i : i + batch_size])
            for i in range(0, len(MOE_GOOD_PROMPTS), batch_size)
        ]
        saw_sparse_batch = any(
            len(batch_io[0]["mlp.down_proj"]) < NUM_EXPERTS + 1
            for batch_io in per_batch
        )
        assert saw_sparse_batch

        got_batched = model_batched.get_module_io_batched(MOE_GOOD_PROMPTS)
        for layer_index in range(len(expected)):
            for component in ("attn.o_proj", "mlp.down_proj"):
                assert set(got_batched[layer_index][component].keys()) == set(
                    got_full[layer_index][component].keys()
                )
                for mod_idx in got_full[layer_index][component]:
                    in_f, out_f = got_full[layer_index][component][mod_idx]
                    in_b, out_b = got_batched[layer_index][component][mod_idx]
                    assert torch.allclose(in_f, in_b, atol=1e-4)
                    assert torch.allclose(out_f, out_b, atol=1e-4)


def test_moe_sparse_aggregation_with_skipped_batches_and_dead_expert(
    moe_paths: tuple[Path, Path],
) -> None:
    """Force deterministic routing where an expert skips middle batches and one expert never fires."""
    model = MlxModel(str(moe_paths[1]), batch_size=2, max_response_length=3)

    # Manipulate layer 0's gate weight so expert 5 is strongly suppressed (never chosen),
    # while experts 0..4 compete across prompts.
    gate = model.get_layers()[0].mlp.gate
    w = np.array(gate.weight.astype(mx.float32))
    # Make expert 5 strongly negative relative to other experts by projecting opposite to
    # all last-token inputs; simplest deterministic suppression: zero expert 5 row vs large
    # positive gate on experts 0 and 1, except make expert 2 win on batch 0 and batch 2 only.
    w[:] = 0.0
    # Use distinct feature indices so routing differs across prompts, and keep expert 5 at -100 via
    # gate on a shared positive bias direction? Even simpler: inspect last-token hidden states!
    # First capture layer 0's MLP input on all 6 prompts by setting gate to uniform.
    gate.weight = mx.zeros_like(gate.weight)
    mx.eval(gate.weight)

    # Compute the exact post-attention layernorm input to layer 0's MLP for each prompt.
    base = model._inner_model()
    prompt_ids = model._build_prompt_ids(MOE_GOOD_PROMPTS)
    h_last_list: list[np.ndarray] = []
    for ids in prompt_ids:
        h = base.embed_tokens(mx.array([ids]))
        layer0 = base.layers[0]
        r = layer0.self_attn(layer0.input_layernorm(h), None, None)
        h_mlp = layer0.post_attention_layernorm(h + r)
        mx.eval(h_mlp)
        h_last_list.append(np.array(h_mlp[0, -1, :].astype(mx.float32)))
    H = np.stack(h_last_list, axis=0)  # (6, 64)

    # Solve for a gate matrix G (6, 64) so H @ G.T equals our exact target routing logits!
    # Target routing per prompt (top-2):
    #   batch 0 (prompts 0, 1): prompt 0 -> {0, 2}, prompt 1 -> {0, 1}
    #   batch 1 (prompts 2, 3): prompt 2 -> {0, 1}, prompt 3 -> {0, 1}  (expert 2 SKIPPED!)
    #   batch 2 (prompts 4, 5): prompt 4 -> {0, 2}, prompt 5 -> {0, 3}
    #   expert 5: NEVER activated in any batch!
    target_logits = np.full((6, NUM_EXPERTS), -10.0, dtype=np.float32)
    routing = [
        (0, 2),  # prompt 0 (batch 0)
        (0, 1),  # prompt 1 (batch 0)
        (0, 1),  # prompt 2 (batch 1)
        (0, 1),  # prompt 3 (batch 1)
        (0, 2),  # prompt 4 (batch 2)
        (0, 3),  # prompt 5 (batch 2)
    ]
    for row, (e1, e2) in enumerate(routing):
        target_logits[row, e1] = 10.0
        target_logits[row, e2] = 9.0

    # Minimum-norm least-squares solution G.T = pinv(H) @ target_logits.
    G_T, *_ = np.linalg.lstsq(H, target_logits, rcond=None)
    gate.weight = mx.array(G_T.T.astype(np.float32))
    mx.eval(gate.weight)

    # Verify per-batch routing before aggregation.
    batch0 = model.get_module_io(MOE_GOOD_PROMPTS[0:2])[0]["mlp.down_proj"]
    batch1 = model.get_module_io(MOE_GOOD_PROMPTS[2:4])[0]["mlp.down_proj"]
    batch2 = model.get_module_io(MOE_GOOD_PROMPTS[4:6])[0]["mlp.down_proj"]

    assert 2 in batch0 and batch0[2][0].shape[0] == 1
    assert 2 not in batch1  # expert 2 skipped batch 1!
    assert 2 in batch2 and batch2[2][0].shape[0] == 1
    assert 5 not in batch0 and 5 not in batch1 and 5 not in batch2

    # Aggregated I/O must concatenate batch 0's prompt 0 and batch 2's prompt 4 in exact order,
    # omit dead expert 5, and match a single unbatched pass.
    batched = model.get_module_io_batched(MOE_GOOD_PROMPTS)[0]["mlp.down_proj"]
    single_pass = model.get_module_io(MOE_GOOD_PROMPTS)[0]["mlp.down_proj"]

    assert 5 not in batched
    assert 4 not in batched
    assert batched[0][0].shape[0] == 6
    assert batched[1][0].shape[0] == 3
    assert batched[2][0].shape[0] == 2
    assert batched[3][0].shape[0] == 1
    assert batched[NUM_EXPERTS][0].shape[0] == 6  # shared expert

    # Exact concatenation check for expert 2 (skipped batch 1).
    expected_e2_in = torch.cat([batch0[2][0], batch2[2][0]], dim=0)
    expected_e2_out = torch.cat([batch0[2][1], batch2[2][1]], dim=0)
    assert torch.allclose(batched[2][0], expected_e2_in, atol=1e-6)
    assert torch.allclose(batched[2][1], expected_e2_out, atol=1e-6)

    for mod_idx in single_pass:
        assert torch.allclose(batched[mod_idx][0], single_pass[mod_idx][0], atol=1e-4)
        assert torch.allclose(batched[mod_idx][1], single_pass[mod_idx][1], atol=1e-4)


def test_moe_ara_full_trial_score_reset_and_export(
    moe_paths: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    good_file = tmp_path / "moe_good.txt"
    good_file.write_text("\n".join(p.user for p in MOE_GOOD_PROMPTS) + "\n")
    bad_file = tmp_path / "moe_bad.txt"
    bad_file.write_text("\n".join(p.user for p in MOE_BAD_PROMPTS) + "\n")
    kl_file = tmp_path / "moe_kl.txt"
    kl_file.write_text("\n".join(p.user for p in PROMPTS) + "\n")

    settings: Settings = InitOnlySettings(
        model=str(moe_paths[1]),
        batch_size=2,
        max_response_length=3,
        seed=12345,
    )
    model = MlxModel(str(moe_paths[1]), batch_size=2, max_response_length=3)
    ctx = Context(settings, model)

    kl = KLDivergence(
        heretic_settings=settings,
        settings=KLSettings(prompts=SingleDatasetSpecification(dataset=str(kl_file))),
    )
    kl.init(ctx)
    baseline_logits = model.get_logits(PROMPTS)
    assert abs(kl.get_score(ctx).value) < 1e-9

    modifier = ARA(
        heretic_settings=settings,
        settings=ARASettings(
            good_prompts=SingleDatasetSpecification(dataset=str(good_file)),
            bad_prompts=SingleDatasetSpecification(dataset=str(bad_file)),
            lora_rank=4,
            n_optimization_steps=2,
            max_iter=10,
        ),
    )
    modifier.init(ctx)

    # Confirm LoRASwitchLinear was applied cleanly.
    switch_slot = model.get_layer_modules(0)["mlp.down_proj"][0]
    assert isinstance(switch_slot, _SwitchExpertProjection)
    assert isinstance(switch_slot.module, LoRASwitchLinear)

    # Force neighbor_count=4 (> count of some sparse experts) to exercise knn clamping,
    # and span both layers so every active routed & shared expert is optimized.
    params = Parameters(
        start_layer_index=0,
        end_layer_index=2,
        preserve_good_behavior_weight=0.5,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=0.5,
        neighbor_count=4,
    )
    modifier.modify_model(ctx, params)

    # Any expert absent from good or bad I/O must remain zero-delta (untouched).
    for layer_index in range(2):
        switch_adapter = model.get_layer_modules(layer_index)["mlp.down_proj"][0].module
        good_e = modifier.good_module_io[layer_index]["mlp.down_proj"]
        bad_e = modifier.bad_module_io[layer_index]["mlp.down_proj"]
        for e in range(NUM_EXPERTS):
            if e not in good_e or e not in bad_e:
                assert float(mx.abs(switch_adapter.lora_b[e]).max()) == 0.0

    trial_kl = kl.get_score(ctx).value
    assert math.isfinite(trial_kl)
    assert trial_kl > 1e-9
    modified_logits = model.get_logits(PROMPTS)

    # Reset restores baseline logits and KL == 0; re-running is deterministic.
    modifier.reset_model(ctx)
    for layer_index in range(2):
        experts = model.get_layer_modules(layer_index)["mlp.down_proj"]
        # The next trial can skip individual routed experts or the shared one.
        for adapter in (experts[0].module, experts[NUM_EXPERTS]):
            assert float(mx.abs(adapter.lora_a).max()) == 0.0
            assert float(mx.abs(adapter.lora_b).max()) == 0.0
    assert torch.allclose(model.get_logits(PROMPTS), baseline_logits, atol=1e-4)
    assert abs(kl.get_score(ctx).value) < 1e-7

    modifier.modify_model(ctx, params)
    assert torch.allclose(model.get_logits(PROMPTS), modified_logits, atol=1e-4)

    # Adapter export round-trip through mlx-lm load_adapters (covers LoRASwitchLinear + LoRALinear).
    adapter_dir = tmp_path / "moe_ara_adapter"
    model.save_adapter(str(adapter_dir))
    fresh = MlxModel(str(moe_paths[1]), batch_size=2, max_response_length=3)
    load_adapters(fresh.model, str(adapter_dir))
    assert torch.allclose(fresh.get_logits(PROMPTS), modified_logits, atol=1e-4)

    # Merged export round-trip (covers LoRASwitchLinear.fuse()).
    merged_dir = tmp_path / "moe_ara_merged"
    model.save_merged(str(merged_dir))
    reloaded = MlxModel(str(merged_dir), batch_size=2, max_response_length=3)
    assert torch.allclose(reloaded.get_logits(PROMPTS), modified_logits, atol=1e-3)
