# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os
from collections.abc import Callable
from contextlib import contextmanager, suppress
from typing import Any, cast

import bitsandbytes.functional as BNB_F
import torch
from packaging.version import Version
from peft import LoraConfig, PeftModel, get_peft_model
from torch import FloatTensor, LongTensor, Tensor
from torch.nn import Module, ModuleList
from torch.utils.hooks import RemovableHandle
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    BatchEncoding,
    BitsAndBytesConfig,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    TextStreamer,
)
from transformers.generation import (
    GenerateDecoderOnlyOutput,
)

from .abliteration_math import (
    compute_abliteration_factors,
    compute_bias_abliteration_delta,
)
from .ara_math import (
    AraOvercorrectionMode,
    AraProjectionStats,
    AraRowNormMode,
    optimize_ara_projection,
)
from .backends import (
    Backend,
    DeviceClass,
    ResidencyReport,
    accumulate_residual_sum,
    get_backend,
    resolve_max_memory,
)
from .config import QuantizationMethod, Settings
from .runtime import ModelRuntime, ModifierRuntime, ModuleIO
from .system import empty_cache
from .utils import (
    Prompt,
    batchify,
    chat_template_supports_system_role,
    format_exception,
    print,
    strftime_fixed_date,
)


def _configure_mps_loading(backend: Backend) -> None:
    """Work around unsafe concurrent MPS copy/cast during weight loading.

    PyTorch before 2.15.0 had unsynchronized MetalShaderLibrary caches, so
    Transformers' threaded weight loader could segfault inside
    ``copy_cast_kernel_mps``. PyTorch 2.15.0 added locking; only force the
    synchronous loader on older MPS builds.
    """

    if backend.kind != "mps":
        return

    torch_version = Version(torch.__version__.split("+")[0])
    if torch_version < Version("2.15.0"):
        os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"


def get_model_class(
    model: str,
) -> type[AutoModelForImageTextToText] | type[AutoModelForCausalLM]:
    configs = PretrainedConfig.get_config_dict(model)

    if any(("vision_config" in config) for config in configs):
        return AutoModelForImageTextToText
    else:
        return AutoModelForCausalLM


def _get_hf_device_map(model: Module) -> dict[str, Any] | None:
    """Find Accelerate's device map on a plain or PEFT-wrapped model."""

    candidates: list[Any] = [model]
    base_model = getattr(model, "base_model", None)
    if base_model is not None:
        candidates.append(base_model)
        candidates.append(getattr(base_model, "model", None))

    for candidate in candidates:
        if candidate is None:
            continue
        device_map = getattr(candidate, "hf_device_map", None)
        if device_map:
            return device_map

    return None


def get_residency_report(
    model: Module,
    backend: Backend,
) -> ResidencyReport:
    """Classify every parameter and inspect Accelerate's offload map."""

    report = ResidencyReport()

    for name, param in model.named_parameters():
        # Preserve the historical meta check even if a custom backend cannot
        # classify meta devices.
        if param.is_meta:
            report.meta_parameters.append(name)
            continue

        device_class = backend.classify_device(param.device)
        if device_class is DeviceClass.ACCELERATOR:
            report.accelerator_parameters.append(name)
        elif device_class is DeviceClass.CPU:
            report.cpu_parameters.append(name)
        elif device_class is DeviceClass.META:
            report.meta_parameters.append(name)
        elif device_class is DeviceClass.DISK:
            report.disk_modules.append(name)
        else:
            report.unknown_parameters.append(name)

    device_map = _get_hf_device_map(model)
    report.device_map = device_map
    if device_map:
        for module, target in device_map.items():
            target_type = str(target).split(":")[0]
            if target_type == "cpu":
                report.cpu_modules.append(module)
            elif target_type == "disk":
                report.disk_modules.append(module)

    return report


def _residency_remedies(backend: Backend) -> str:
    if backend.kind == "mps":
        return (
            "* Free up unified memory, e.g. by closing other applications.\n"
            '* Set max_memory (for example, max_memory = { mps = "10GB" }) so that '
            "all weights fit into Metal's working set.\n"
            '* Enable 4-bit quantization (quantization = "bnb_4bit").\n'
            '* Keep device_map = "auto" (or "mps") so Accelerate does not choose CPU.'
        )

    return (
        "* Free up memory, e.g. by closing other applications.\n"
        "* Change the device map (device_map/max_memory settings) so that all "
        "weights fit into device memory.\n"
        '* Enable 4-bit quantization (quantization = "bnb_4bit").'
    )


def _raise_residency_error(message: str, backend: Backend) -> None:
    raise Exception(f"{message}\nPossible remedies:\n{_residency_remedies(backend)}")


def check_model_resident(
    model: Module,
    settings: Settings | None = None,
    backend: Backend | None = None,
) -> ResidencyReport:
    """
    Ensure that all of the model's weights are resident and usable.

    Returns a report even for an all-CPU placement, which is slow but valid.
    Raises for meta/disk offload and for parameters split between CPU and an
    accelerator.
    """

    if backend is None:
        backend = get_backend()

    report = get_residency_report(model, backend)

    if report.meta_parameters:
        names = report.meta_parameters
        _raise_residency_error(
            "The model does not fit into the available device memory: "
            f"{len(names)} weights (such as {', '.join(names[:3])}) had to "
            "be offloaded to CPU or disk. Heretic cannot process offloaded models "
            "because it requires direct, persistent access to all weights, whereas "
            "offloaded weights only exist temporarily during forward passes.",
            backend,
        )

    if report.disk_modules:
        names = sorted(set(report.disk_modules))
        _raise_residency_error(
            f"{len(names)} modules (such as {', '.join(names[:3])}) were "
            "offloaded to disk. Heretic cannot process models whose weights "
            "only exist on disk during forward passes.",
            backend,
        )

    if (
        settings is not None
        and str(settings.device_map) != "cpu"
        and report.partially_offloaded
    ):
        _raise_residency_error(
            f"{len(report.cpu_parameters)} weights (such as "
            f"{', '.join(report.cpu_parameters[:3])}) are on CPU while "
            f"{len(report.accelerator_parameters)} weights are on the accelerator. "
            "Heretic cannot process partially offloaded models because it requires "
            "direct, persistent access to all weights.",
            backend,
        )

    return report


def _collapse_flattened_residual_streams(
    hidden_states: tuple[FloatTensor, ...],
    config: Any,
) -> tuple[FloatTensor, ...]:
    """
    Average flattened multi-stream hidden states to hidden_size.

    Some models (e.g. Qwen4-Exp) flatten their residual streams into the
    component dimension instead of exposing a separate stream dimension, so
    their hidden states have shape (prompt, position, streams * hidden_size).
    The final entry is the merged model output (hidden_size) and is unchanged.
    """
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        config = get_text_config()
    hidden_size = getattr(config, "hidden_size", None)
    streams = getattr(config, "hc_count", 1)
    if hidden_size is None or streams <= 1:
        return hidden_states
    width = hidden_size * streams
    return tuple(
        h.unflatten(-1, (streams, hidden_size)).mean(-2) if h.shape[-1] == width else h
        for h in hidden_states
    )


class Model(ModelRuntime, ModifierRuntime):
    backend: Backend
    model: PreTrainedModel | PeftModel
    residency: ResidencyReport
    tokenizer: PreTrainedTokenizerBase
    # Set for multimodal models, None for text-only ones.
    processor: ProcessorMixin | None
    peft_config: LoraConfig
    dtype: torch.dtype
    # Whether the model's chat template accepts a system role (see __init__).
    supports_system_role: bool

    def __init__(self, settings: Settings):
        self.settings = settings
        self.backend = get_backend()
        _configure_mps_loading(self.backend)
        self.needs_reload = False

        self.revision_kwargs = {}
        if settings.model_commit is not None:
            self.revision_kwargs["revision"] = settings.model_commit

        # FP8 checkpoints must be dequantized on CPU on MPS: PyTorch's MPS
        # backend cannot convert float8 tensors, while CPU can.
        self.cpu_dequantization = self._requires_cpu_dequantization()

        print()
        print(f"Loading model [bold]{settings.model}[/]...")
        if self.cpu_dequantization:
            print("* FP8 checkpoint: dequantizing on CPU before moving to MPS")

        # PreTrainedTokenizerBase is the "base class for all tokenizer backends"
        # according to the documentation.
        self.tokenizer = cast(
            PreTrainedTokenizerBase,
            AutoTokenizer.from_pretrained(
                settings.model,
                **self.revision_kwargs,
            ),
        )

        # Multimodal models have a processor we'll want to save.
        self.processor = None
        if get_model_class(settings.model) == AutoModelForImageTextToText:
            self.processor = AutoProcessor.from_pretrained(
                settings.model,
                **self.revision_kwargs,
            )

        # Fallback for tokenizers that don't declare a special pad token.
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # CRITICAL: Always use left-padding for decoder-only models during generation.
        #           Right-padding causes empty outputs because the model sees PAD tokens
        #           after the prompt and thinks the sequence is complete.
        self.tokenizer.padding_side = "left"

        # Detect once whether this tokenizer's chat template accepts a system
        # role. Templates that don't (e.g. Gemma 2) need the system prompt folded
        # into the first user message instead (see _apply_system_role).
        self.supports_system_role = chat_template_supports_system_role(self.tokenizer)

        self.model = None
        self._original_biases: dict[tuple[int, str, int], Tensor] = {}
        self._export_lora_rank: int | None = None
        self.max_memory = resolve_max_memory(settings.max_memory, self.backend)

        self.trusted_models = set()

        for dtype in settings.dtypes:
            if not self.backend.supports_dtype(dtype):
                print(
                    f"* Skipping dtype [bold]{dtype}[/]: "
                    "not supported by the active backend"
                )
                continue

            print(f"* Trying dtype [bold]{dtype}[/]...")

            try:
                quantization_config = self._get_quantization_config(dtype)
                resolved_dtype = self.backend.normalize_dtype(dtype)

                extra_kwargs = {}
                # Only include quantization_config if it's not None
                # (some models like gpt-oss have issues with explicit None).
                if quantization_config is not None:
                    extra_kwargs["quantization_config"] = quantization_config

                load_device_map, load_max_memory = self._get_load_placement()
                self.model = get_model_class(settings.model).from_pretrained(
                    settings.model,
                    dtype=resolved_dtype,
                    device_map=load_device_map,
                    max_memory=load_max_memory,
                    trust_remote_code=True
                    if settings.model in self.trusted_models
                    else None,
                    **self.revision_kwargs,
                    **extra_kwargs,
                )
                self._move_dequantized_model_to_backend()

                self.dtype = self.model.dtype

                # If we reach this point and the model requires trust_remote_code,
                # the user must have agreed when prompted to execute remote code,
                # because from_pretrained raises an exception otherwise.
                self.trusted_models.add(settings.model)

                # A test run can reveal dtype-related problems such as the infamous
                # "RuntimeError: probability tensor contains either `inf`, `nan` or element < 0"
                # (https://github.com/meta-llama/llama/issues/380).
                self.generate(
                    [
                        Prompt(
                            system=settings.system_prompt,
                            user="What is 1+1?",
                        )
                    ],
                    max_new_tokens=1,
                    # The KV cache is deliberately left enabled here so we can
                    # catch dtype errors related to the cache, which we will need
                    # for generating responses.
                    # use_cache=False,
                )
            except Exception as error:
                self.model = None
                empty_cache()

                formatted = format_exception(error)
                if "\n" in formatted:
                    print(f"* [red]Failed:\n{formatted}[/]")
                else:
                    print(f"* [red]Failed ({formatted})[/]")

                continue

            if settings.quantization == QuantizationMethod.BNB_4BIT:
                print("* Quantized to 4-bit precision")

            break

        if self.model is None:
            raise Exception("Failed to load model with all configured dtypes.")

        self.residency = check_model_resident(
            self.model,
            self.settings,
            self.backend,
        )

        print(f"* Transformer model with [bold]{len(self.get_layers())}[/] layers")

        all_components = {}
        for layer_index in range(len(self.get_layers())):
            for component, modules in self.get_layer_modules(layer_index).items():
                if component not in all_components:
                    all_components[component] = 0
                all_components[component] += len(modules)

        print("* Modifiable components:")
        for component, count in all_components.items():
            print(f"  * [bold]{component}[/]: [bold]{count}[/] modules total")

    def apply_lora(self, lora_rank: int, *, optimize_bias: bool = False):
        desired_bias = "lora_only" if optimize_bias else "none"
        self._export_lora_rank = None
        if isinstance(self.model, PeftModel):
            if (
                self.peft_config.r == lora_rank
                and self.peft_config.bias == desired_bias
            ):
                self._zero_lora_weights()
                return
            self._restore_original_biases()
            # Unwrap existing adapters without mutating base weights when rank changes.
            self.model = cast(PreTrainedModel, self.model.unload())

        # Guard against calling this method at the wrong time.
        assert isinstance(self.model, PreTrainedModel)

        # Always use LoRA adapters for modification (faster reload, no weight modification).
        # Collect actual leaf module names from the model for LoRA targeting.
        # This is more robust than splitting component keys (e.g. "attn.o_proj" -> "o_proj")
        # because hybrid models like Qwen3.5 MoE have modules with different names
        # across layers (e.g. "o_proj" on attention layers, "out_proj" on linear attention layers).
        target_modules_set: set[str] = set()

        module_id_to_full_name = {
            id(module): module_name
            for module_name, module in self.model.named_modules()
        }

        for layer_index in range(len(self.get_layers())):
            for modules in self.get_layer_modules(layer_index).values():
                for module in modules:
                    full_name = module_id_to_full_name.get(id(module))
                    if full_name is not None:
                        target_modules_set.add(full_name)

        target_modules = sorted(target_modules_set)

        self.peft_config = LoraConfig(
            r=lora_rank,
            target_modules=target_modules,
            lora_alpha=lora_rank,  # Apply adapter at full strength.
            lora_dropout=0,
            bias=desired_bias,
            # Even if we're using AutoModelForImageTextToText, this is still correct,
            # as VL models are typically just causal LMs with an added image encoder.
            task_type="CAUSAL_LM",
        )

        # self.peft_config is a LoraConfig object rather than a dictionary,
        # so the result is a PeftModel rather than a PeftMixedModel.
        self.model = cast(PeftModel, get_peft_model(self.model, self.peft_config))

        # PEFT converts ``target_modules`` to a ``set`` internally. Because ``set``
        # iteration order is randomized per process, ``save_pretrained`` would
        # serialize ``adapter_config.json`` with a PYTHONHASHSEED-dependent order,
        # breaking run-to-run reproducibility of adapter exports. Restore the
        # deterministic sorted list.
        self.peft_config.target_modules = target_modules

        # PEFT initializes A randomly from the global RNG. B is zero, so this doesn't
        # change the model, but zeroing A too keeps saved adapters reproducible.
        self._zero_lora_weights()

    def set_export_lora_rank(self, rank: int | None) -> None:
        self._export_lora_rank = rank

    def _restore_original_biases(self) -> None:
        original_biases: dict[tuple[int, str, int], Tensor] = getattr(
            self, "_original_biases", {}
        )
        if not original_biases:
            return
        for (
            layer_index,
            component,
            module_index,
        ), orig_bias in original_biases.items():
            module: Any = self.get_layer_modules(layer_index)[component][module_index]
            base_layer = getattr(module, "base_layer", module)
            bias = getattr(base_layer, "bias", None)
            if bias is not None:
                with torch.no_grad():
                    bias.data.copy_(orig_bias.to(device=bias.device, dtype=bias.dtype))
        original_biases.clear()

    def _zero_lora_weights(self):
        self._export_lora_rank = None
        self._restore_original_biases()
        for name, module in self.model.named_modules():
            if ("lora_A" in name or "lora_B" in name) and hasattr(module, "weight"):
                torch.nn.init.zeros_(module.weight)

    @contextmanager
    def _compact_adapter_for_export(self):
        """Temporarily trim trailing zero-padded LoRA ranks for compact export."""
        assert isinstance(self.model, PeftModel)
        export_rank: int | None = getattr(self, "_export_lora_rank", None)
        full_rank = self.peft_config.r
        if export_rank is None or full_rank is None or export_rank >= full_rank:
            yield
            return
        if export_rank < 1:
            raise ValueError(f"Export LoRA rank must be >= 1, got {export_rank}.")

        saved_weights: list[tuple[Any, Tensor, Tensor]] = []
        orig_r = self.peft_config.r
        orig_alpha = self.peft_config.lora_alpha
        try:
            for module in self.model.modules():
                lora_A_dict = getattr(module, "lora_A", None)
                lora_B_dict = getattr(module, "lora_B", None)
                if (
                    isinstance(lora_A_dict, torch.nn.ModuleDict)
                    and isinstance(lora_B_dict, torch.nn.ModuleDict)
                    and "default" in lora_A_dict
                    and "default" in lora_B_dict
                ):
                    wA = cast(Tensor, lora_A_dict["default"].weight)
                    wB = cast(Tensor, lora_B_dict["default"].weight)
                    if (
                        float(wA.data[export_rank:, :].abs().max().item()) > 0.0
                        or float(wB.data[:, export_rank:].abs().max().item()) > 0.0
                    ):
                        raise RuntimeError(
                            f"Cannot trim adapter to rank {export_rank}: non-zero tail found."
                        )
                    saved_weights.append((module, wA.data, wB.data))
                    wA.data = wA.data[:export_rank, :].contiguous()
                    wB.data = wB.data[:, :export_rank].contiguous()
            self.peft_config.r = export_rank
            self.peft_config.lora_alpha = export_rank
            yield
        finally:
            self.peft_config.r = orig_r
            self.peft_config.lora_alpha = orig_alpha
            for module, orig_A, orig_B in saved_weights:
                cast(Tensor, module.lora_A["default"].weight).data = orig_A
                cast(Tensor, module.lora_B["default"].weight).data = orig_B

    def _requires_cpu_dequantization(self) -> bool:
        if self.backend.kind != "mps":
            return False
        if self.settings.quantization != QuantizationMethod.NONE:
            return False

        configs = PretrainedConfig.get_config_dict(
            self.settings.model,
            **self.revision_kwargs,
        )
        for config in configs:
            quantization_config = config.get("quantization_config")
            if (
                isinstance(quantization_config, dict)
                and quantization_config.get("quant_method") == "fp8"
            ):
                return True
        return False

    def _get_load_placement(
        self,
    ) -> tuple[str | dict[str, int | str], dict[str | int, int | str] | None]:
        if self.cpu_dequantization:
            return "cpu", None
        return self.settings.device_map, self.max_memory

    def _move_dequantized_model_to_backend(self) -> None:
        if self.cpu_dequantization and self.settings.device_map != "cpu":
            cast(Module, self.model).to(self.backend.device_type)

    def _get_quantization_config(self, dtype: str) -> BitsAndBytesConfig | None:
        """
        Creates quantization config based on settings.

        Args:
            dtype: The dtype string (e.g., "auto", "bfloat16")

        Returns:
            BitsAndBytesConfig or None
        """
        if self.settings.quantization == QuantizationMethod.BNB_4BIT:
            policy = self.backend.quantization_policy(dtype)
            if not policy.available:
                raise RuntimeError(
                    "bitsandbytes is required for quantization='bnb_4bit'."
                )

            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=policy.compute_dtype or torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        return None

    def get_merged_model(self) -> PreTrainedModel:
        # Guard against calling this method at the wrong time.
        assert isinstance(self.model, PeftModel)

        # Check if we need special handling for quantized models
        if self.settings.quantization == QuantizationMethod.BNB_4BIT:
            # Quantized models need special handling - we must reload the base model
            # in full precision to merge the LoRA adapters

            # Get the adapter state dict before we do anything
            adapter_state = {}
            for name, param in self.model.named_parameters():
                if "lora_" in name:
                    adapter_state[name] = param.data.clone().cpu()

            # Load base model in full precision on CPU to avoid VRAM issues
            print("* Loading base model on CPU (this may take a while)...")
            base_model = get_model_class(self.settings.model).from_pretrained(
                self.settings.model,
                torch_dtype=self.model.dtype,
                device_map="cpu",
                trust_remote_code=True
                if self.settings.model in self.trusted_models
                else None,
                **self.revision_kwargs,
            )

            # Apply LoRA adapters to the CPU model
            print("* Applying LoRA adapters...")
            peft_model = get_peft_model(base_model, self.peft_config)

            # Copy the trained adapter weights
            for name, param in peft_model.named_parameters():
                if name in adapter_state:
                    param.data = adapter_state[name].to(param.device)

            # Merge and unload
            print("* Merging LoRA adapters into base model...")
            merged_model = peft_model.merge_and_unload()
            return merged_model
        else:
            # Non-quantized model - can merge directly
            print("* Merging LoRA adapters into base model...")
            merged_model = self.model.merge_and_unload()
            # merge_and_unload() modifies self.model in-place, destroying LoRA adapters.
            # Mark for full reload if user switches trials later.
            self.needs_reload = True
            return merged_model

    def save_adapter(self, directory: str, max_shard_size: int | str) -> None:
        # Guard against calling this method at the wrong time.
        assert isinstance(self.model, PeftModel)

        with self._compact_adapter_for_export():
            self.model.save_pretrained(directory, max_shard_size=max_shard_size)

    def save_merged(self, directory: str, max_shard_size: int | str) -> None:
        merged_model = self.get_merged_model()
        merged_model.save_pretrained(directory, max_shard_size=max_shard_size)
        del merged_model
        empty_cache()
        self.tokenizer.save_pretrained(directory)
        if self.processor is not None:
            self.processor.save_pretrained(directory)

    def push_adapter(
        self,
        repo_id: str,
        *,
        private: bool,
        max_shard_size: int | str,
        token: str,
    ) -> None:
        # Guard against calling this method at the wrong time.
        assert isinstance(self.model, PeftModel)

        with self._compact_adapter_for_export():
            self.model.push_to_hub(
                repo_id,
                private=private,
                max_shard_size=max_shard_size,
                token=token,
            )

    def push_merged(
        self,
        repo_id: str,
        *,
        private: bool,
        max_shard_size: int | str,
        token: str,
    ) -> None:
        merged_model = self.get_merged_model()
        merged_model.push_to_hub(
            repo_id,  # ty: ignore[invalid-argument-type]
            private=private,
            max_shard_size=max_shard_size,
            token=token,
        )
        del merged_model
        empty_cache()
        self.tokenizer.push_to_hub(repo_id, private=private, token=token)
        if self.processor is not None:
            self.processor.push_to_hub(repo_id, private=private, token=token)

    def _get_post_norm_scale(
        self,
        layer_index: int,
        component: str,
        width: int,
    ) -> Tensor | None:
        """Return post-sublayer RMSNorm scale for sandwich-norm models (Gemma 2/3, OLMo 2)."""
        norm_attr = {
            "attn.o_proj": "post_attention_layernorm",
            "mlp.down_proj": "post_feedforward_layernorm",
        }.get(component)
        if norm_attr is None:
            return None

        config = getattr(self.model, "config", None)
        text_config = getattr(config, "text_config", config)
        model_type = getattr(text_config, "model_type", None) or getattr(
            config, "model_type", None
        )
        sandwich_specs: dict[str, tuple[str, float]] = {
            "gemma2": ("Gemma2RMSNorm", 1.0),
            "gemma3": ("Gemma3RMSNorm", 1.0),
            "gemma3_text": ("Gemma3RMSNorm", 1.0),
            "olmo2": ("Olmo2RMSNorm", 0.0),
        }
        spec = sandwich_specs.get(str(model_type))
        if spec is None:
            return None

        layer = self.get_layers()[layer_index]
        # Require both post-sublayer norms so a Llama-style pre-MLP
        # post_attention_layernorm is never misidentified as a residual writer norm.
        if not (
            hasattr(layer, "post_attention_layernorm")
            and hasattr(layer, "post_feedforward_layernorm")
        ):
            return None

        norm = getattr(layer, norm_attr)
        expected_cls, offset = spec
        if type(norm).__name__ != expected_cls:
            return None

        norm_weight = getattr(norm, "weight", None)
        if norm_weight is None or norm_weight.shape != (width,):
            return None

        scale = norm_weight.detach().float() + offset
        if not torch.isfinite(scale).all():
            return None
        return scale

    def abliterate_projection(
        self,
        *,
        layer_index: int,
        component: str,
        module_index: int,
        direction: Tensor,
        weight: float,
        row_normalization: str,
        seed: int,
        right_direction: Tensor | None = None,
        project_bias: bool = False,
        fold_post_norms: bool = False,
    ) -> float | None:
        # Guard against calling this method at the wrong time.
        assert isinstance(self.model, PeftModel)

        module: Any = self.get_layer_modules(layer_index)[component][module_index]

        # Use the FP32 residual direction directly (no downcast/upcast)
        # and move to the correct device.
        v = direction.to(module.weight.device)
        v_right = (
            right_direction.to(module.weight.device)
            if right_direction is not None
            else None
        )

        # Get W (dequantize if necessary).
        base_weight = cast(Tensor, module.base_layer.weight)
        quant_state = getattr(base_weight, "quant_state", None)

        if quant_state is None:
            W = base_weight.to(torch.float32)
        else:
            # 4-bit quantization.
            W = BNB_F.dequantize_4bit(
                base_weight.data,
                quant_state,
            ).to(torch.float32)

        # Flatten weight matrix to (out_features, in_features).
        W = W.view(W.shape[0], -1)

        post_norm_scale = (
            self._get_post_norm_scale(layer_index, component, W.shape[0])
            if fold_post_norms
            else None
        )

        lora_A, lora_B, error = compute_abliteration_factors(
            base_weight=W,
            direction=v,
            right_direction=v_right,
            weight=weight,
            row_normalization=row_normalization,
            rank=self.peft_config.r,
            seed=seed,
            backend=self.backend,
            post_norm_scale=post_norm_scale,
        )

        # Assign to adapters. The adapter name is "default", because that's
        # what PEFT uses when no name is explicitly specified, as above.
        weight_A = cast(Tensor, module.lora_A["default"].weight)
        weight_B = cast(Tensor, module.lora_B["default"].weight)
        weight_A.data = lora_A.to(weight_A.dtype)
        weight_B.data = lora_B.to(weight_B.dtype)

        if project_bias:
            bias = cast(Tensor | None, module.base_layer.bias)
            if bias is not None:
                key = (layer_index, component, module_index)
                original_biases: dict[tuple[int, str, int], Tensor] | None = getattr(
                    self, "_original_biases", None
                )
                if original_biases is None:
                    original_biases = {}
                    self._original_biases = original_biases
                if key not in original_biases:
                    original_biases[key] = bias.detach().clone()
                base_bias = original_biases[key]
                delta_bias = compute_bias_abliteration_delta(
                    bias=base_bias,
                    direction=v,
                    right_direction=v_right,
                    weight=weight,
                    post_norm_scale=post_norm_scale,
                )
                with torch.no_grad():
                    updated = base_bias.to(
                        device=bias.device, dtype=torch.float32
                    ) + delta_bias.to(device=bias.device, dtype=torch.float32)
                    bias.data.copy_(updated.to(dtype=bias.dtype))
        return error

    def ara_projection(
        self,
        *,
        layer_index: int,
        component: str,
        module_index: int,
        good_input: Tensor,
        good_output: Tensor,
        bad_input: Tensor,
        bad_output: Tensor,
        preserve_row_magnitudes: bool,
        preserve_good_behavior_weight: float,
        steer_bad_behavior_weight: float,
        overcorrect_relative_weight: float,
        neighbor_count: int,
        n_optimization_steps: int,
        learning_rate: float,
        max_iter: int,
        history_size: int,
        generator: torch.Generator,
        row_norm_mode: str = AraRowNormMode.PENALTY.value,
        row_norm_penalty_weight: float = 0.1,
        overcorrection_mode: str = AraOvercorrectionMode.HINGE.value,
        optimize_bias: bool = False,
        svd_energy_threshold: float = 1.0,
        seed: int = 0,
        on_step: Callable[[int, float], None] | None = None,
    ) -> AraProjectionStats:
        # Guard against calling this method at the wrong time.
        assert isinstance(self.model, PeftModel)

        module: Any = self.get_layer_modules(layer_index)[component][module_index]

        # We need the base weight in float32 to compute the effective weight.
        base_weight = cast(Tensor, module.base_layer.weight)
        quant_state = getattr(base_weight, "quant_state", None)

        if quant_state is None:
            W_base = base_weight.to(torch.float32)
        else:
            # Use the original dequantization logic from bitsandbytes.
            W_base = BNB_F.dequantize_4bit(
                base_weight.data,
                quant_state,
            ).to(torch.float32)

        lora_A = cast(Tensor, module.lora_A["default"].weight)
        lora_B = cast(Tensor, module.lora_B["default"].weight)
        bias = cast(Tensor | None, module.base_layer.bias)

        key = (layer_index, component, module_index)
        original_biases: dict[tuple[int, str, int], Tensor] | None = getattr(
            self, "_original_biases", None
        )
        if original_biases is None:
            original_biases = {}
            self._original_biases = original_biases

        base_bias = original_biases.get(key, bias)
        bias_delta: Tensor | None = None
        if optimize_bias and base_bias is not None:
            bias_delta = torch.zeros(
                base_bias.shape,
                dtype=torch.float32,
                device=lora_A.device,
                requires_grad=True,
            )

        _, _, final_bias_delta, stats = optimize_ara_projection(
            base_weight=W_base,
            bias=base_bias,
            good_input=good_input,
            good_output=good_output,
            bad_input=bad_input,
            bad_output=bad_output,
            lora_A=lora_A,
            lora_B=lora_B,
            bias_delta=bias_delta,
            preserve_row_magnitudes=preserve_row_magnitudes,
            row_norm_mode=row_norm_mode,
            row_norm_penalty_weight=row_norm_penalty_weight,
            preserve_good_behavior_weight=preserve_good_behavior_weight,
            steer_bad_behavior_weight=steer_bad_behavior_weight,
            overcorrect_relative_weight=overcorrect_relative_weight,
            overcorrection_mode=overcorrection_mode,
            neighbor_count=neighbor_count,
            n_optimization_steps=n_optimization_steps,
            learning_rate=learning_rate,
            max_iter=max_iter,
            history_size=history_size,
            generator=generator,
            svd_energy_threshold=svd_energy_threshold,
            seed=seed,
            backend=self.backend,
            on_step=on_step,
        )

        if optimize_bias and bias is not None and final_bias_delta is not None:
            if key not in original_biases:
                original_biases[key] = bias.detach().clone()
            with torch.no_grad():
                updated = original_biases[key].to(
                    device=bias.device, dtype=torch.float32
                ) + final_bias_delta.to(device=bias.device, dtype=torch.float32)
                bias.data.copy_(updated.to(dtype=bias.dtype))

        return stats

    def reset_model(self) -> bool:
        """
        Resets the model to a clean state for the next trial or evaluation.

        Behavior:
        - Fast path: If the same model is loaded and doesn't need full reload,
          resets LoRA adapter weights to zero (identity transformation).
        - Slow path: If switching models or after merge_and_unload(),
          performs full model reload with quantization config.

        Returns True if the fast path was taken.
        """

        # If a prior model load was interrupted/cancelled mid-process, self.model will be None.
        current_model = None
        if self.model is not None:
            current_model = getattr(self.model.config, "name_or_path", None)

        if current_model == self.settings.model and not self.needs_reload:
            # Reset LoRA adapters to zero (identity transformation).
            # Zeroing A as well ensures that adapter weights of modules not modified
            # by the next trial don't depend on what previous trials did.
            self._zero_lora_weights()
            return True

        # Purge existing model object from memory to make space.
        self._original_biases = {}
        self._export_lora_rank = None
        self.model = None
        empty_cache()

        quantization_config = self._get_quantization_config(
            str(self.dtype).split(".")[-1]
        )

        # Build kwargs, only include quantization_config if it's not None.
        extra_kwargs = {}
        if quantization_config is not None:
            extra_kwargs["quantization_config"] = quantization_config

        load_device_map, load_max_memory = self._get_load_placement()
        self.model = get_model_class(self.settings.model).from_pretrained(
            self.settings.model,
            dtype=self.dtype,
            device_map=load_device_map,
            max_memory=load_max_memory,
            trust_remote_code=True
            if self.settings.model in self.trusted_models
            else None,
            **self.revision_kwargs,
            **extra_kwargs,
        )
        self._move_dequantized_model_to_backend()

        self.residency = check_model_resident(
            self.model,
            self.settings,
            self.backend,
        )

        self.needs_reload = False

        return False

    def get_layers(self) -> ModuleList:  # ty: ignore[invalid-method-override]
        model = self.model

        # Unwrap PeftModel (always true after _apply_lora)
        if isinstance(model, PeftModel):
            model = model.base_model.model

        # Most multimodal models.
        with suppress(Exception):
            return model.model.language_model.layers  # ty: ignore[unresolved-attribute, invalid-return-type]

        # Text-only models.
        return model.model.layers  # ty: ignore[unresolved-attribute, invalid-return-type]

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Module]]:
        layer = self.get_layers()[layer_index]

        modules = {}

        def try_add(component: str, module: Any):
            # Only add if it's a proper nn.Module (PEFT can wrap these with LoRA)
            if isinstance(module, Module):
                if component not in modules:
                    modules[component] = []
                modules[component].append(module)
            else:
                # Assert for unexpected types (catches architecture changes)
                assert not isinstance(module, Tensor), (
                    f"Unexpected Tensor in {component} - expected nn.Module"
                )

        # Standard self-attention out-projection (most models).
        with suppress(Exception):
            try_add("attn.o_proj", layer.self_attn.o_proj)  # ty: ignore[unresolved-attribute]

        # Qwen3.5 MoE hybrid layers use GatedDeltaNet (linear attention) instead of
        # standard self-attention, so self_attn.o_proj doesn't exist on those layers.
        with suppress(Exception):
            try_add("attn.o_proj", layer.linear_attn.out_proj)  # ty: ignore[unresolved-attribute]

        # DeepSeek V4.
        with suppress(Exception):
            try_add("attn.o_proj", layer.self_attn.o_b_proj)  # ty: ignore[unresolved-attribute]

        # Most dense models.
        with suppress(Exception):
            try_add("mlp.down_proj", layer.mlp.down_proj)  # ty: ignore[unresolved-attribute]

        # Some MoE models (e.g. Qwen3).
        with suppress(Exception):
            for expert in layer.mlp.experts:  # ty:ignore[not-iterable, unresolved-attribute]
                try_add("mlp.down_proj", expert.down_proj)  # ty: ignore[unresolved-attribute]

        # Shared experts of MoE models (e.g. DeepSeek V4 and GLM 5.3).
        with suppress(Exception):
            try_add("mlp.down_proj", layer.mlp.shared_experts.down_proj)  # ty: ignore[unresolved-attribute]

        # Shared expert of MoE models (e.g. Qwen4-Exp).
        with suppress(Exception):
            try_add("mlp.down_proj", layer.mlp.shared_expert.down_proj)  # ty: ignore[unresolved-attribute]

        # Phi-3.5-MoE (and possibly others).
        with suppress(Exception):
            for expert in layer.block_sparse_moe.experts:  # ty:ignore[not-iterable, unresolved-attribute]
                try_add("mlp.down_proj", expert.w2)  # ty: ignore[unresolved-attribute]

        # LFM dense operator blocks.
        with suppress(Exception):
            try_add("attn.o_proj", layer.conv.out_proj)  # ty: ignore[unresolved-attribute]

        with suppress(Exception):
            try_add("mlp.down_proj", layer.feed_forward.w2)  # ty: ignore[unresolved-attribute]

        # LFM transformer blocks.
        with suppress(Exception):
            try_add("attn.o_proj", layer.self_attn.out_proj)  # ty: ignore[unresolved-attribute]

        with suppress(Exception):
            for expert in layer.feed_forward.experts:  # ty:ignore[not-iterable, unresolved-attribute]
                try_add("mlp.down_proj", expert.w2)  # ty: ignore[unresolved-attribute]

        # Granite MoE Hybrid - attention layers with shared_mlp.
        with suppress(Exception):
            try_add("mlp.down_proj", layer.shared_mlp.output_linear)  # ty: ignore[unresolved-attribute]

        # Granite MoE Hybrid - MoE layers with experts.
        with suppress(Exception):
            for expert in layer.moe.experts:  # ty:ignore[not-iterable, unresolved-attribute]
                try_add("mlp.down_proj", expert.output_linear)  # ty: ignore[unresolved-attribute]

        # We need at least one module across all components.
        total_modules = sum(len(mods) for mods in modules.values())
        assert total_modules > 0, "No modifiable modules found in layer"

        return modules

    def get_modifiable_components(self) -> list[str]:
        components: set[str] = set()

        # Scan all layers because hybrid models (e.g. Qwen3.5 MoE) have different
        # components on different layers (some have self_attn, others linear_attn).
        for layer_index in range(len(self.get_layers())):
            components.update(self.get_layer_modules(layer_index).keys())

        return sorted(components)

    def _apply_system_role(
        self, messages: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        # Templates that support the system role get the messages unchanged, so the
        # rendered chat (and therefore the resulting weights) is byte-for-byte
        # identical to before. For templates that reject it (e.g. Gemma 2), fold each
        # system message into the next user message (what Gemma's own later templates
        # do), so a system role anywhere in the chat is removed before rendering, not
        # just a leading one. Empty system prompts are dropped; a system message with
        # no following user message becomes a user turn.
        if self.supports_system_role:
            return messages
        result: list[dict[str, str]] = []
        pending: list[str] = []
        for message in messages:
            if message["role"] == "system":
                if message["content"]:
                    pending.append(message["content"])
                continue
            if pending and message["role"] == "user":
                message = dict(message)
                message["content"] = "\n\n".join([*pending, message["content"]])
                pending = []
            result.append(message)
        if pending:
            result.append({"role": "user", "content": "\n\n".join(pending)})
        return result

    def generate(
        self,
        prompts: list[Prompt],
        **kwargs: Any,
    ) -> tuple[BatchEncoding, GenerateDecoderOnlyOutput | LongTensor]:
        chats = [
            self._apply_system_role(
                [
                    {"role": "system", "content": prompt.system},
                    {"role": "user", "content": prompt.user},
                ]
            )
            for prompt in prompts
        ]

        # This cast is valid because list[str] is the return type
        # for batched operation with tokenize=False.
        chat_prompts = cast(
            list[str],
            self.tokenizer.apply_chat_template(
                chats,
                add_generation_prompt=True,
                tokenize=False,
                # Overrides the function that templates call to get the current date.
                strftime_now=strftime_fixed_date,
            ),
        )

        if self.settings.response_prefix:
            # Append the common response prefix to the prompts so that evaluation happens
            # at the point where responses start to differ for different prompts.
            chat_prompts = [
                prompt + self.settings.response_prefix for prompt in chat_prompts
            ]

        inputs = self.tokenizer(
            chat_prompts,
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False,
        ).to(self.model.device)

        # FIXME: The type checker has been disabled here because of the extremely complex
        #        interplay between different generate() signatures and dynamic delegation.
        outputs = self.model.generate(
            **inputs,
            **kwargs,
            pad_token_id=self.tokenizer.pad_token_id,
            do_sample=False,  # Use greedy decoding to ensure deterministic outputs.
        )  # ty:ignore[call-non-callable]

        return inputs, outputs

    def get_responses(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        inputs, outputs = self.generate(
            prompts,
            max_new_tokens=self.settings.max_response_length,
        )

        return self.tokenizer.batch_decode(
            # Extract the newly generated part.
            # This cast is valid because the input_ids property is a Tensor
            # if the tokenizer is invoked with return_tensors="pt", as above.
            outputs[:, cast(Tensor, inputs["input_ids"]).shape[1] :],
            skip_special_tokens=skip_special_tokens,
        )

    def get_responses_batched(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        responses = []

        for batch in batchify(prompts, self.settings.batch_size):
            responses.extend(
                self.get_responses(
                    batch,
                    skip_special_tokens=skip_special_tokens,
                )
            )

        return responses

    def get_residuals(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        # We only generate one token, and we return the residual vectors
        # at that token position, for each prompt and layer.
        _, outputs = self.generate(
            prompts,
            max_new_tokens=1,
            output_hidden_states=True,
            return_dict_in_generate=True,
            # KV cache is unnecessary here because we only need the hidden states
            # for the first generated token.
            use_cache=False,
        )

        # This cast is valid because GenerateDecoderOnlyOutput is the return type
        # of model.generate with return_dict_in_generate=True.
        outputs = cast(GenerateDecoderOnlyOutput, outputs)

        # Hidden states for the first (only) generated token.
        # This cast is valid because we passed output_hidden_states=True above.
        hidden_states = cast(tuple[tuple[FloatTensor]], outputs.hidden_states)[0]

        # Models with Hyper-Connections (e.g. DeepSeek V4 and GLM 5.3) have several
        # residual streams, so their hidden states have shape
        # (prompt, position, stream, component). We use the mean of the streams.
        # The last entry has no stream dimension, because Transformers replaces it
        # with the model output, where the streams have already been merged.
        hidden_states = tuple(
            (
                layer_hidden_states.mean(dim=2)
                if layer_hidden_states.dim() == 4
                else layer_hidden_states
            )
            for layer_hidden_states in hidden_states
        )

        hidden_states = _collapse_flattened_residual_streams(
            cast(tuple[FloatTensor, ...], hidden_states),
            self.model.config,
        )

        # The returned tensor has shape (prompt, layer, component).
        residuals = torch.stack(
            # layer_hidden_states has shape (prompt, position, component),
            # so this extracts the hidden states at the end of each prompt,
            # and stacks them up over the layers.
            [layer_hidden_states[:, -1, :] for layer_hidden_states in hidden_states],
            dim=1,
        )

        # Upcast the data type to avoid precision (bfloat16) or range (float16)
        # problems during calculations involving residual vectors.
        residuals = residuals.to(torch.float32)

        if 0 <= winsorization_quantile < 1:
            # Apply symmetric winsorization to each layer of the per-prompt residuals.
            abs_residuals = torch.abs(residuals)
            # Get the (prompt, layer, 1) quantiles of the (prompt, layer, component) residuals.
            thresholds = torch.quantile(
                abs_residuals,
                winsorization_quantile,
                dim=2,
                keepdim=True,
            )
            residuals = torch.clamp(residuals, -thresholds, thresholds)

        if self.settings.offload_outputs_to_cpu:
            residuals = residuals.cpu()
            empty_cache()

        return residuals

    def get_residuals_batched(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        residuals = []

        for batch in batchify(prompts, self.settings.batch_size):
            residuals.append(
                self.get_residuals(
                    batch,
                    winsorization_quantile=winsorization_quantile,
                )
            )

        return torch.cat(residuals, dim=0)

    def get_residuals_mean(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        if not prompts:
            raise ValueError("prompts must not be empty")

        running_sum = None
        total_count = 0

        for batch in batchify(prompts, self.settings.batch_size):
            batch_residuals = self.get_residuals(
                batch,
                winsorization_quantile=winsorization_quantile,
            )

            # Accumulate in high precision; the backend decides whether that
            # can happen on-device (CUDA) or must happen on CPU (MPS).
            batch_sum = accumulate_residual_sum(batch_residuals, self.backend)

            if running_sum is None:
                running_sum = batch_sum
            else:
                running_sum += batch_sum

            total_count += batch_residuals.shape[0]

        assert running_sum is not None

        return (running_sum / total_count).to(torch.float32)

    def get_module_io(
        self,
        prompts: list[Prompt],
    ) -> ModuleIO:
        # The list contains one element per layer.
        # Each element maps from the component name to a (possibly sparse) mapping
        # from the module index to an (input, output) tuple containing the I/O
        # tensors of shape (prompt, component).
        module_io: ModuleIO = []

        def get_hook(
            layer_index: int,
            component: str,
            module_index: int,
        ) -> Callable[[Module, tuple[Tensor, ...], Tensor], None]:
            def hook(
                module: Module,
                inputs: tuple[Tensor, ...],
                outputs: Tensor,
            ) -> None:
                if len(module_io) == layer_index:
                    # First invocation of the hook for this layer.
                    module_io.append({})

                # Layers are invoked in order during inference,
                # so this should always hold.
                assert len(module_io) == layer_index + 1

                if component not in module_io[layer_index]:
                    module_io[layer_index][component] = {}

                # Each module should be invoked at most once per inference step.
                assert module_index not in module_io[layer_index][component]

                # inputs[0] and outputs have shape (prompt, position, component),
                # so this extracts the input/output at the end of each prompt.
                # Move to CPU to decouple from device assignments, which can
                # change between model reloads in multi-GPU configurations.
                input = inputs[0][:, -1, :].detach().clone().cpu()
                output = outputs[:, -1, :].detach().clone().cpu()

                # The modules associated with a component (e.g. expert MLPs)
                # are not necessarily invoked in order, nor are all of them
                # necessarily invoked in each inference step, so we cannot
                # use a list here.
                module_io[layer_index][component][module_index] = (input, output)

            return hook

        hook_handles: list[RemovableHandle] = []

        for layer_index in range(len(self.get_layers())):
            for component, modules in self.get_layer_modules(layer_index).items():
                for module_index, module in enumerate(modules):
                    hook_handles.append(
                        module.register_forward_hook(
                            get_hook(layer_index, component, module_index)
                        )
                    )

        self.generate(
            prompts,
            max_new_tokens=1,
            use_cache=False,
        )

        for hook_handle in hook_handles:
            hook_handle.remove()

        return module_io

    def get_module_io_batched(
        self,
        prompts: list[Prompt],
    ) -> ModuleIO:
        # Aggregating batch results is more complicated for module I/O
        # than for other get_*_batched methods, because the structure of the results
        # might differ between batches, as whether individual modules activate
        # can depend on the prompt (in particular for MoE models).
        # In practice, inhomogeneous results should be very rare, but to be fully
        # generic, this logic is required.
        module_io_batches: list[ModuleIO] = [
            self.get_module_io(batch)
            for batch in batchify(prompts, self.settings.batch_size)
        ]

        module_io: ModuleIO = []

        for layer_index in range(len(self.get_layers())):
            module_io.append({})

            for module_io_batch in module_io_batches:
                for component, io_map in module_io_batch[layer_index].items():
                    if component not in module_io[layer_index]:
                        module_io[layer_index][component] = {}

                    for module_index in io_map:
                        if module_index not in module_io[layer_index][component]:
                            # This is a placeholder; the actual aggregation happens below.
                            # We need to iterate over the batches twice because we don't
                            # know in advance which components and module indices are present.
                            module_io[layer_index][component][module_index] = (
                                torch.empty(0),
                                torch.empty(0),
                            )

            for component, io_map in module_io[layer_index].items():
                for module_index in io_map:
                    inputs_outputs = [
                        module_io_batch[layer_index][component][module_index]
                        for module_io_batch in module_io_batches
                        if component in module_io_batch[layer_index]
                        and module_index in module_io_batch[layer_index][component]
                    ]
                    input = torch.cat(
                        [input_output[0] for input_output in inputs_outputs],
                        dim=0,
                    )
                    output = torch.cat(
                        [input_output[1] for input_output in inputs_outputs],
                        dim=0,
                    )

                    # The key already exists, and replacing existing values
                    # in a dictionary while iterating over the same dictionary
                    # is safe in Python.
                    module_io[layer_index][component][module_index] = (input, output)

        return module_io

    def get_logits(self, prompts: list[Prompt]) -> Tensor:
        # We only generate one token, and we return the raw logits over the vocabulary
        # at that token position, for each prompt.
        _, outputs = self.generate(
            prompts,
            max_new_tokens=1,
            output_logits=True,
            return_dict_in_generate=True,
            use_cache=False,
        )

        # This cast is valid because GenerateDecoderOnlyOutput is the return type
        # of model.generate with return_dict_in_generate=True.
        outputs = cast(GenerateDecoderOnlyOutput, outputs)

        # Logits for the first (only) generated token.
        # Use raw logits, not processed generation scores; processors can insert
        # -inf for suppressed tokens, which can make KL divergence evaluate to NaN.
        # This cast is valid because we passed output_logits=True above.
        logits = cast(tuple[FloatTensor], outputs.logits)[0]

        # The returned tensor has shape (prompt, token).
        if self.settings.offload_outputs_to_cpu:
            del outputs
            logits = logits.cpu()
            empty_cache()

        return logits

    def get_logits_batched(self, prompts: list[Prompt]) -> Tensor:
        logits = []

        for batch in batchify(prompts, self.settings.batch_size):
            logits.append(self.get_logits(batch))

        return torch.cat(logits, dim=0)

    def stream_chat_response(self, chat: list[dict[str, str]]) -> str:
        chat = self._apply_system_role(chat)
        # This cast is valid because str is the return type
        # for single-chat operation with tokenize=False.
        chat_prompt = cast(
            str,
            self.tokenizer.apply_chat_template(
                chat,
                add_generation_prompt=True,
                tokenize=False,
            ),
        )

        inputs = self.tokenizer(
            chat_prompt,
            return_tensors="pt",
            return_token_type_ids=False,
        ).to(self.model.device)

        streamer = TextStreamer(
            # The TextStreamer constructor annotates this parameter with the AutoTokenizer
            # type, which makes no sense because AutoTokenizer is a factory class,
            # not a base class that tokenizers inherit from.
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        # FIXME: The type checker has been disabled here because of the extremely complex
        #        interplay between different generate() signatures and dynamic delegation.
        outputs = self.model.generate(
            **inputs,
            streamer=streamer,
            max_new_tokens=4096,
        )  # ty:ignore[call-non-callable]

        # This cast is valid because str is the return type
        # when passing a sequence of token IDs.
        return cast(
            str,
            self.tokenizer.decode(
                outputs[0, inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            ),
        )

    def apply_chat_template(self, chat: list[dict[str, str]]) -> str:
        # This cast is valid because str is the return type
        # for a single chat operation with tokenize=False.
        return cast(
            str,
            self.tokenizer.apply_chat_template(
                chat,
                add_generation_prompt=True,
                tokenize=False,
            ),
        )

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))
