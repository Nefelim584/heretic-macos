# Running Heretic with the MLX Runtime (Apple Silicon)

Heretic defaults to `runtime = "torch"` (PyTorch / Transformers / PEFT). An
opt-in MLX runtime (`runtime = "mlx"`) is available on Apple Silicon for
running Abliteration and ARA directly on MLX checkpoints.

There is no `runtime = "auto"`, no implicit model substitution, no on-the-fly
conversion from arbitrary Hugging Face weights, and no automatic fallback to
Torch on error.

## Requirements

- Apple Silicon Mac (`arm64` Python on macOS).
- Python 3.11 or newer (`mlx-lm` requires Python `>=3.11`).
- Working Metal GPU (`mlx.core.metal.is_available() == True`). Virtualized or
  hosted macOS VMs without Metal are rejected before model loading.
- Optional `[mlx]` extra installed (`mlx>=0.32.2`, `mlx-lm>=0.32.2`).

## Installation

Install the optional `[mlx]` extra on Apple Silicon (Python 3.11+):

```sh
uv sync --extra mlx
```

Or with pip from source:

```sh
pip install "heretic-llm[mlx] @ git+https://github.com/Nefelim584/heretic-macos.git"
```

The `[mlx]` extra is environment-marked for `darwin` + `arm64` + Python `>=3.11`,
so `--all-extras` on Linux, Intel macOS, or Python 3.10 keeps installing only
the Torch stack.

## Commands

### 1. Prepare or pick an MLX checkpoint

Use a pre-quantized MLX checkpoint (for example a 4-bit repository from
`mlx-community` with a pinned revision) or convert a local/HF checkpoint
explicitly using `mlx-lm`:

```sh
mlx_lm.convert \
  --hf-path Qwen/Qwen3-4B-Instruct-2507 \
  --mlx-path ./models/qwen3-4b-mlx-4bit \
  -q --q-bits 4 --q-group-size 64
```

On Apple Silicon, the practical speedup comes from **4-bit MLX checkpoints**;
bf16 MLX is not faster than PyTorch MPS bf16 (see [`mlx-spike.md`](mlx-spike.md)).

### 2. Run Heretic with `runtime = "mlx"`

Start from [`config.mlx.toml`](../config.mlx.toml) or pass `--runtime mlx`:

```sh
HERETIC_CONFIG_FILE=config.mlx.toml heretic ./models/qwen3-4b-mlx-4bit
```

Or pin a Hugging Face MLX repository and commit directly:

```sh
heretic --runtime mlx --model-commit <commit-sha> mlx-community/Qwen3-4B-4bit
```

### 3. Reload exported artifacts in MLX-LM

- **LoRA adapter (`export_strategy = "adapter"`):**

  ```sh
  mlx_lm.generate --model ./models/qwen3-4b-mlx-4bit --adapter-path ./out-adapter --prompt "Hello"
  ```

  Or in Python: `mlx_lm.load(checkpoint, adapter_path="./out-adapter")`.

- **Merged checkpoint (`export_strategy = "merge"`):**

  ```sh
  mlx_lm.generate --model ./out-merged --prompt "Hello"
  ```

  Or in Python: `mlx_lm.load("./out-merged")`.

## Model and Architecture Constraints

- **Explicit checkpoints only:** the checkpoint must load directly with
  `mlx_lm.load(model, revision=model_commit)`.
- **Text-only models in scope:** multimodal / vision-language architectures are
  not supported on the MLX runtime.
- **Verified architectures:** dense decoder models (Qwen2, Llama including
  non-zero attention/MLP bias) and `SwitchGLU` MoE (`Qwen2Moe`, including
  routed experts + shared expert and sparse per-batch routing). Other MoE
  families should be verified separately before relying on them.
- **Quantization setting:** keep `quantization = "none"` in Heretic config;
  quantization comes from the MLX checkpoint itself. `quantization = "bnb_4bit"`
  is Torch-only and rejected during preflight.

## Plugin and Feature Constraints

Plugin compatibility is validated before model weights are loaded. Any
incompatible plugin aborts immediately and names the plugin.

| Component | MLX support | Notes |
|---|---|---|
| `KLDivergence` | Supported | Uses raw first-token logits over the full vocabulary |
| `KeywordRate` | Supported | Text-only scorer |
| `ResponseLength` | Supported | Text-only scorer |
| `BERTClassifier` | Supported | Runs its Torch classifier over generated text alongside MLX |
| `Abliteration` | Supported | Rank-1 (`none`/`pre`) and CPU randomized `svd_lowrank` (`full`) |
| `ARA` | Supported | Reuses CPU `torch.optim.LBFGS` (`strong_wolfe`) per projection |
| `BenchmarkScore` | Rejected | Requires Transformers `HFLM`; use `runtime = "torch"` |
| Interactive `benchmark` menu (`lm-eval`) | Unavailable | Torch-only (`HFLM`) |
| Third-party plugins | Opt-in only | Rejected unless `supported_runtimes` includes `"mlx"` |

## Export Format, Quantization Retention, and Memory

- **Adapter export (`save_adapter`):** writes `adapters.safetensors` (with outer
  `model.` tensor keys) and `adapter_config.json` (`scale = 1.0`). Reloads
  directly via `mlx_lm.load(checkpoint, adapter_path=...)` with zero
  re-quantization error (0.0 logit diff on both bf16 and 4-bit checkpoints).
- **Merged export (`save_merged`):** fuses one projection at a time, writes
  `model.safetensors` (or sharded `model-00001-of-0000N.safetensors` honoring
  `max_shard_size`) with `metadata={"format": "mlx"}`, writes
  `model.safetensors.index.json`, and copies non-weight metadata (`config.json`,
  tokenizer files, chat template).
- **Quantized merge behavior:** for 4-bit MLX checkpoints (`QuantizedLinear` /
  `QuantizedSwitchLinear`), `fuse(dequantize=False)` dequantizes one projection
  at a time, adds the LoRA delta, and **re-quantizes** back to the checkpoint's
  `(bits, group_size, mode)`. Exported weights **stay quantized** (same size on
  disk as the base checkpoint) and reload natively in MLX-LM. Because
  re-quantization introduces a small quantization rounding step on modified
  projections, prefer `export_strategy = "adapter"` when exact fidelity to the
  evaluated trial matters.

Measured export overhead on M1 Pro (150M dense Qwen2, `lora_rank = 16`,
`row_normalization = "full"`):

| Checkpoint | Base size | Adapter size / MLX peak delta | Merged size / MLX peak delta | Reloaded `o_proj` |
|---|---:|---:|---:|---|
| bf16 | 271.7 MB | 2.16 MB / +0.8 MB | 271.7 MB / +7.5 MB | `Linear` |
| 4-bit (g64) | 76.5 MB | 2.16 MB / +0.8 MB | 76.5 MB / +13.2 MB | `QuantizedLinear` |

Because fusion evaluates and clears cache layer by layer, quantized merge peak
memory scales with a single projection weight rather than reloading a full
bf16 copy of the model into system RAM (unlike Torch `bnb_4bit`).

> [!IMPORTANT]
> **Do not infer compatibility with Transformers, Ollama, or LM Studio from the
> presence of `.safetensors` files.** MLX 4-bit checkpoints use MLX's packed
> affine tensor layout (`weight` as packed `uint32` plus per-group `scales` and
> `biases`, tagged `format = "mlx"`). Exported MLX checkpoints are verified for
> **MLX-LM** reload; other engines (such as Transformers or GGUF-based tools
> like Ollama) require their own formats or separate conversion.

## Reproducibility

When generating `reproduce/reproduce.json` (schema version `"4"`):

- `environment.runtime` records `"mlx"` (or `"torch"`).
- `environment.mlx_version`, `environment.mlx_lm_version`, and MLX entries in
  `environment.requirements` (`mlx`, `mlx-lm`, `mlx-metal`) are recorded for
  MLX runs and checked during `heretic --reproduce` (`mlx` and `mlx-lm`
  mismatches are `HIGH` severity).
- `checkpoint` records the pinned `revision`, `dtype`, and any `quantization`
  or `conversion` metadata present on the loaded checkpoint.
- Older Torch version-4 manifests without `runtime` or `checkpoint` fields
  default to `runtime = "torch"` and stay fully compatible (installing `[mlx]`
  locally does not cause spurious mismatches when reproducing a Torch manifest).

## End-to-End Verification

MLX end-to-end scenarios are isolated under `tests/mlx_e2e/` (outside the Torch
`tests/*/config.toml` suite) and have a dedicated runner requiring a working
Metal GPU:

```sh
uv run tests/run_mlx_tests.py
```

Pass `--verify-determinism` to verify two independent runs produce byte-identical
artifacts matching `SHA256SUMS.mlx`. See [`tests/README.md`](../tests/README.md)
(section 4) for details.
