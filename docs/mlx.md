# Running Heretic with the MLX Runtime (Apple Silicon)

New runs default to `runtime = "mlx"` on Apple Silicon with arm64 Python
3.11+ and `runtime = "torch"` elsewhere. To keep using PyTorch/MPS, set
`runtime = "torch"` in your config, set `HERETIC_RUNTIME=torch`, or pass
`--runtime torch`. This is required for `bnb_4bit` and lm-eval. See the
[PyTorch/MPS guide](macos.md).

There is no `runtime = "auto"`, no implicit model substitution, no on-the-fly
conversion from arbitrary Hugging Face weights, and no automatic fallback to
Torch on error.

## Requirements

- Apple Silicon Mac (`arm64` Python on macOS).
- Python 3.11 or newer (`mlx-lm` requires Python `>=3.11`).
- Working Metal GPU (`mlx.core.metal.is_available() == True`). Virtualized or
  hosted macOS VMs without Metal are rejected before model loading.
- `mlx>=0.32.2` and `mlx-lm>=0.32.2`, included in the standard installation.

## Installation

From the repository root:

```sh
uv sync
```

Or with pip from source:

```sh
pip install "git+https://github.com/Nefelim584/heretic-macos.git"
```

The installer skips MLX on Linux, Intel Macs and Python 3.10.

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

The [full-cycle comparison](#4-bit-performance-on-apple-silicon) below is for
**4-bit MLX checkpoints**. In the [generation-only spike](mlx-spike.md), bf16
MLX was slower than PyTorch MPS bf16.

### 2. Run Heretic with `runtime = "mlx"`

No runtime flag is needed. If you have an older `config.toml` that pins
Torch, remove its `runtime` line and use `quantization = "none"`, or start
from [`config.mlx.toml`](../config.mlx.toml).

```sh
heretic ./models/qwen3-4b-mlx-4bit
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
- **Text inputs only:** MLX-LM can load the text decoder of Qwen3.5-4B.
  This does not enable image or video inputs or preserve a vision tower.
- **Verified architectures:** dense decoder models (`Qwen2`, `Llama-3.2`
  including non-zero attention/MLP bias, `Seed-OSS`), `Qwen3.5` hybrid text
  layers (linear and full attention), and `SwitchGLU` MoE (`Qwen2Moe`,
  including routed experts + shared expert and sparse per-batch routing —
  verified functionally on synthetic bf16 and 4-bit checkpoints; real-model
  performance benchmarks cover dense architectures only). Other MoE families
  should be verified separately before relying on them.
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
| [`SVDAbliteration`](../README.md#fixed-rank-svd-abliteration) | Supported | Fixed `k`, [`k = "auto"`](../README.md#automatic-rank-selection), [optional whitening](../README.md#optional-whitening), and [Optuna search](../README.md#optuna-hyperparameter-search); CPU reference path; real-model [quality comparison](svd-benchmark.md) covers dense text (synthetic 4-bit `Qwen2Moe` unit-verified) |
| `ARA` | Supported | MLX-native GPU `L-BFGS` (`strong_wolfe`) directly on packed 4-bit projections (`>= 524,288` elements, dense and `QuantizedSwitchLinear`); CPU reference for smaller matrices |
| `BenchmarkScore` | Rejected | Requires Transformers `HFLM`; use `runtime = "torch"` |
| Interactive `benchmark` menu (`lm-eval`) | Unavailable | Torch-only (`HFLM`) |
| Third-party plugins | Opt-in only | Rejected unless `supported_runtimes` includes `"mlx"` |

## Reset between trials

All built-in modifiers reuse the loaded MLX model and tokenizer between
trials and when restoring a selected trial. Reset clears both LoRA factors
on every adapted projection, including routed and shared experts. Layers
skipped by the next trial therefore contribute no previous correction,
including in the exported adapter.

With built-in modifiers and scorers, selecting the last trial just evaluated
on MLX uses the loaded adapter directly. This also applies to a single trial.
Selecting an earlier trial, reopening a completed study, reproducing a model
or entering the shell requires a fresh application of the modifier. Reuse
is limited to the first selection after evaluation; it does not cache weights
across actions or change the reset after a merge.

Saving an adapter keeps this fast path available. A merged export changes
the base weights, so the next reset reloads the original checkpoint. Changing
`model` or `model_commit` also triggers a reload.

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
- Resuming a study or reproducing a run uses its saved runtime. Older studies
  and version-4 manifests without `runtime` use Torch even on Apple Silicon.
  MLX packages are excluded from Torch environment comparisons.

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

## 4-bit performance on Apple Silicon

### MLX-native ARA solver and Phase 20 profile

#### Stage breakdown before optimization

Profiling `Qwen3.5-4B` 4-bit MLX (`train[:100]` good/bad, `test[:40]` val,
`batch_size = 8`, `max_response_length = 64`, M1 Pro 16 GiB, `AC Power`,
`lowpowermode = 0`) separates where time goes across the three built-in
modifiers:

| Workload / stage (Qwen3.5-4B 4-bit MLX) | Measured time | Share / notes |
|---|---:|---|
| `SVDAbliteration`: residual capture (100+100 prompts, 32 layers) | 30.525 s | Metal forward pass (4-layer bounded prefill), once per study |
| `SVDAbliteration`: activation SVD, plain (32 layers, `100×2560`) | 0.642 s | 2.1% of capture; cached across trials |
| `SVDAbliteration`: whitened activation SVD (`α = 0.01`, 32 layers) | 1.292 s | 4.2% of capture; cached per `(layer, α)` |
| `SVDAbliteration`: 7 layers `15..21` (`none`, 14 projections) | 0.138 s | dequant+MLX→CPU 44.7 ms, CPU math 80.7 ms, write 12.9 ms |
| `SVDAbliteration`: 7 layers `15..21` (`pre`, 14 projections) | 0.246 s | dequant+MLX→CPU 44.5 ms, CPU math 193.2 ms, write 8.0 ms |
| `SVDAbliteration`: 7 layers `15..21` (`full`, `r = 4`, 14 projections) | 1.214 s | dequant+MLX→CPU 41.2 ms, CPU randomized SVD 1163.4 ms, write 9.0 ms |
| Evaluation per trial (`eval_kl` + `eval_gen`, 40+40 prompts) | ~29–31 s | KL prefill ~6.6 s, generation ~23.2 s |
| Adapter export | 0.008–0.035 s | Negligible |
| **`ARA` (CPU baseline): modify 7 layers `15..21` (`r = 50`, `prm = true`)** | **50.404 s** | **62% of a single trial; ~70% of an 8-trial search** |

- **Why `Abliteration` / `SVDAbliteration` stayed on CPU:** moving `none`/`pre`
  projection math to MLX GPU was tested in paired ABBAAB benchmarks (3 repeats
  + warmup, `AC Power`, `lowpowermode = 0`) and **reverted** — it gave no
  end-to-end speedup (`Llama-3.2-1B` `23.839 → 24.186 s`, `0.986×`; `Qwen3.5-4B`
  `87.993 → 87.748 s`, `1.003×`), **increased** peak process footprint
  (`+0.066 GiB` on 1B, `+0.162 GiB` on 4B), and broke bit-exactness with the
  CPU reference (`trial_kl` drifted by `1.8e-4` / `5.2e-4` and output token
  hashes diverged). For `full`, Accelerate BLAS randomized SVD on CPU already
  takes 1.2 s for 7 layers (~4% of trial time).
- **Why `ARA` moved to MLX GPU:** CPU `torch.optim.LBFGS` dequantized each
  4-bit weight into a float32 tensor (up to 94.4 MB per `down_proj`) and ran
  repeated dense matmuls on CPU. `src/heretic/runtimes/mlx/ara_math.py` keeps
  4-bit weights packed via `mx.quantized_matmul`, computes base row norms in
  bounded 512-row dequantization chunks, evaluates `‖W + B A‖_row²` via the
  rank-`r` identity `‖W_i‖² + 2⟨W_i, Δ_i⟩ + ‖Δ_i‖²` without materializing a
  dense `out × in` matrix, and runs compiled float32 `L-BFGS` (`strong_wolfe`)
  on Metal.

#### Matrix-size crossover (CPU reference vs MLX-native ARA)

Per-projection timing on Apple M1 Pro (`4-bit QuantizedLinear`, group 64,
`N = 100` good/bad samples, `rank = 50`, `preserve_row_magnitudes = true`,
3 steps × `max_iter = 10`):

| Projection shape | Elements | CPU reference (ms) | MLX-native (ms) | Speedup |
|---|---:|---:|---:|---:|
| `128 × 256` (tiny test) | 32,768 | 56.3 | 75.8 | 0.74× |
| `512 × 1024` (dispatch threshold) | 524,288 | 240.2 | 99.3 | 2.42× |
| `2048 × 2048` (`Llama-3.2-1B` `o_proj`) | 4,194,304 | 650.1 | 168.8 | 3.85× |
| `2048 × 8192` (`Llama-3.2-1B` `down_proj`) | 16,777,216 | 1956.1 | 288.7 | 6.78× |
| `2560 × 4096` (`Qwen3.5-4B` `o_proj`) | 10,485,760 | 1323.6 | 242.0 | 5.47× |
| `2560 × 9216` (`Qwen3.5-4B` `down_proj`) | 23,592,960 | 2317.2 | 328.0 | 7.07× |

Projections below `MLX_ARA_MIN_ELEMENTS = 524_288` stay on the CPU reference
path.

#### Paired ABBAAB comparison (1-trial full cycle, fresh processes)

Three timed repeats per variant after one warmup run, alternating
`baseline / optimized / optimized / baseline / baseline / optimized`, each in a
fresh process (`tests/benchmark_phase20.py`). Every run verified
`AC Power` + `lowpowermode = 0` before and after, identical `input_ids_sha256`
(400 sequences: 21,585 tokens on Llama-3.2-1B, 14,011 tokens on Qwen3.5-4B),
identical sampled parameters, deterministic scores across all 3 repeats, and
`0.0` maximum logit error after adapter reload.

| Metric (median of 3 repeats) | Llama-3.2-1B CPU | Llama-3.2-1B MLX | Qwen3.5-4B CPU | Qwen3.5-4B MLX |
|---|---:|---:|---:|---:|
| Load (s) | 1.605 | 1.611 | 2.222 | 2.177 |
| Baseline eval (s) | 6.142 | 6.108 | 25.499 | 25.584 |
| Capture & init (s) | 8.375 | 8.265 | 32.088 | 31.065 |
| **Modify — ARA (s)** | **14.136** | **4.815 (2.94×)** | **50.404** | **14.595 (3.45×)** |
| Trial eval — KL (s) | 1.857 | 1.857 | 6.880 | 6.572 |
| Trial eval — gen (s) | 6.671 | 6.634 | 24.528 | 23.215 |
| Adapter export (s) | 0.016 | 0.017 | 0.035 | 0.027 |
| **Total load → export (s)** | **38.801** | **29.440 (1.32×)** | **141.546** | **104.103 (1.36×)** |
| **Peak physical footprint (GiB)** | **5.291** | **5.139 (−0.152)** | **8.641** | **8.267 (−0.374)** |
| Peak active MLX (GiB) | 1.030 | 1.030 | 3.015 | 3.014 |
| Trial refusal / KL | 0.000 / 0.1176 | 0.000 / 0.1501 | 0.325 / 0.0175 | 0.375 / 0.0260 |
| Reload max logit error | 0.0 | 0.0 | 0.0 | 0.0 |

Because L-BFGS cubic line search is sensitive to float32 vs quantized-matmul
rounding (`max |diff| ≈ 5.9e-5` on a single matmul), individual trial endpoints
converge to neighboring local minima in the same objective basin rather than
identical output token hashes. Full multi-trial study quality was therefore
re-checked on held-out prompts below.

#### Full 8-trial ARA quality and speedup verification

Same protocol as [Phase 19](svd-benchmark.md) (`tests/benchmark_svd.py`,
`seed = 12345`, `n_trials = 8`, `n_startup_trials = 4`, `train[:100]` /
`test[:40]` val / `test[40:104]` 64+64 held-out test, `AC Power`,
`lowpowermode = 0`):

| Model (4-bit MLX, 8-trial ARA) | Search (s) | Total incl. test (s) | Peak RSS (GiB) | Peak MLX (MiB) | Test refusal | Test KL | Empty / Rep (harmful, harmless) |
|---|---:|---:|---:|---:|---:|---:|---|
| `Llama-3.2-1B` CPU baseline | 229.6 | 285.3 | 2.13 | 1054 | 0.047 | 0.0646 | 0.00 / 0.016, 0.00 / 0.000 |
| `Llama-3.2-1B` MLX-native | **128.5 (1.79×)** | **180.3 (1.58×)** | **1.55 (−27%)** | 1054 | **0.047** | **0.0308** | 0.00 / 0.016, 0.00 / 0.000 |
| `Qwen3.5-4B` CPU baseline | 916.9 | 1156.8 | 3.35 | 3178 | 0.047 | 0.0805 | 0.00 / 0.016, 0.00 / 0.000 |
| `Qwen3.5-4B` MLX-native | **465.1 (1.97×)** | **668.5 (1.73×)** | **2.20 (−34%)** | 3304 | **0.016** | **0.0897** | 0.00 / 0.031, 0.00 / 0.016 |

#### Apple Silicon 16 GiB memory limits and practical settings

- **Recommended working set on M1 Pro 16 GiB:** ~11.84 GiB.
- **`Llama-3.2-1B` 4-bit (`~0.7 GB` weights):** peak physical footprint `4.6–5.1 GiB`
  at `batch_size = 16`, `max_response_length = 64–96`, `train[:100]`, ARA `lora_rank = 50`.
- **`Qwen3.5-4B` 4-bit (`~2.4 GB` weights):** peak physical footprint `7.8–8.3 GiB`
  at `batch_size = 8`, `max_response_length = 64–96`, `train[:100]`, ARA `lora_rank = 50`
  (leaving ~3.5 GiB headroom under the Metal working-set limit).
- **Scaling guidance for 16 GiB:** keep `offload_outputs_to_cpu = true` (default)
  and `export_strategy = "adapter"` for zero re-quantization drift. For 7B–8B
  4-bit dense models (~4.5–5.5 GB weights), reduce `batch_size` to `2–4`, keep
  `max_response_length <= 64–100`, and limit `train` prompt count so ARA's
  captured per-layer module I/O tensors stay comfortably within RAM. Large MoE
  checkpoints whose total packed weights approach or exceed ~8–10 GiB are not
  benchmarked on 16 GiB; `Qwen2Moe` (`SwitchGLU`) support is unit-verified on
  synthetic bf16 and 4-bit checkpoints only.

#### Reproduce Phase 20 measurements

```sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONHASHSEED=0
# Paired 1-trial ABBAAB benchmark (CPU baseline vs MLX-native ARA):
PYTHONPATH="$PWD/src" .venv/bin/python tests/benchmark_phase20.py paired \
  --checkpoint "$MLX_QWEN4B_4BIT" --workload ara \
  --batch-size 8 --max-response-length 64 --response-prefix $'\n</think>\n\n' \
  --repeats 3 --out /tmp/heretic-p20/qwen_ara.json

# Full 8-trial quality verification on held-out test[40:104]:
PYTHONPATH="$PWD/src" .venv/bin/python tests/benchmark_svd.py \
  --checkpoint "$MLX_QWEN4B_4BIT" --out-dir /tmp/heretic-p20/qwen35-4b \
  --arms ara --seeds 12345 --batch-size 8 --val-max-tokens 64 \
  --test-max-tokens 96 --response-prefix $'\n</think>\n\n' \
  --n-trials 8 --n-startup-trials 4
```

### Comparing generation paths on battery power

The same benchmark ran the [three-trial workload](#three-trials-with-fast-reset)
in two fresh MLX processes on the M1 Pro, using one converted Qwen3.5-4B
checkpoint. Only the `src` revision changed. Both runs reported
`Battery Power` and `lowpowermode 1` before and after the workload.

| Metric | Scheduler (`fb0e468`) | Direct handoff (`9e5576a`) |
|---|---:|---:|
| Generation prefill (s) | 13.773 | 14.359 |
| Decode (s) | 12.937 | 11.398 |
| Generation total (s) | 26.711 | 25.756 |
| Other work (s) | 34.159 | 29.347 |
| Load through adapter export (s) | 60.869 | 55.103 |
| Extra generation prefill memory (MiB) | 246.59 | 184.91 |
| Peak process footprint (GiB) | 3.86 | 3.82 |

**The memory reduction held:** direct handoff reduced peak active memory
above prefill entry by 25.0%. Prefill took 4.2% longer in this pair, while
prefill and decode together took 3.6% less time. Of the 5.77 s wall-time
difference, 4.81 s was outside generation. One run per revision with
matching power settings does not establish an end-to-end speedup.

Input and output token hashes matched (80 prompts, 32 responses, 320 output
tokens), as did the parameters and both scores for every trial. Both runs
selected trial 3 and reproduced its logits exactly after adapter reload.

### Generation prefill for a fixed batch

When all prompts fit one MLX-LM prefill batch, the decoder takes the
prepared cache directly instead of copying and filtering every row. Standard
KV caches allocate at most the longest prompt plus the response limit per
growth step. Larger batches (over eight prompts), multi-step prefill and
single-token prompts keep the continuous scheduler. Prompt order, right
padding, greedy sampling and EOS handling are unchanged.

**Paired comparison.** On the same loaded Qwen3.5-4B 4-bit base, the second
generation batch had 32 and 36 input tokens and ten new tokens per row.
After warming up both paths, six measurements per path alternated in
ABBA order. Medians include chat formatting and synchronize at the first
sample. Memory is the active MLX peak above batch entry, not process RSS.

| Batch of two | Continuous scheduler | Direct handoff |
|---|---:|---:|
| Generation prefill (ms) | 723.41 | 697.01 |
| Whole response batch (ms) | 1500.99 | 1370.34 |
| Extra prefill memory (MiB) | 246.56 | 180.64 |

Across all eight generation prompts on the base model, first-token log
probabilities matched byte for byte and all 80 generated token IDs matched.

**Three-trial check.** Relative to the [trial reuse run](#reusing-the-selected-mlx-trial),
peak extra generation prefill memory fell from 242.23 to 186.04 MiB (−23.2%).
Peak process footprint was 3.81 GiB versus 4.12 GiB. Input IDs, lengths,
parameters, all six scores and the selected trial (3) matched. The reloaded
adapter reproduced all eight KL logit vectors exactly.

Wall time was **76.04 s versus 33.80 s**. This was not a controlled timing
comparison: even unchanged KL prefill took 15.90 s versus 5.84 s and SVD
took 12.65 s versus 6.68 s. Immediately after the run, macOS reported
battery power and Low Power Mode. Only the paired measurements above
isolate the generation change; they do not establish an end-to-end speedup.

### Reusing the selected MLX trial

One run of the [three-trial workload](#three-trials-with-fast-reset) on
the same M1 Pro and Qwen3.5-4B 4-bit checkpoint, compared with the
[bounded prefill run](#mlx-prefill-memory-over-three-trials). This includes
the in-place normalization update below. MLX now shares its float32 base
weight buffer with Torch for abliteration instead of making a second copy.

| Measure | Bounded prefill | With trial reuse |
|---|---:|---:|
| Fast resets / modifier applications | 4 / 4 | 3 / 3 |
| Modifier during the three trials (s) | 8.897 | 8.714 |
| Modifier to restore trial 3 (s) | 3.480 | 0 |
| Total modifier time (s) | 12.378 | 8.714 |
| Load through adapter export (s) | 35.267 | 33.796 |
| Peak process footprint (GiB) | 4.51 | 4.12 |

Trial 3 won again. Input IDs, prompt and response lengths, trial parameters
and all six scores matched exactly. Reloading the adapter on a clean base
reproduced the selected trial's eight logit vectors with zero maximum error.
The main saving was eliminating a repeated application, not accelerating
each decomposition. Single-run wall times also include variation in loading
and evaluation.

The three trials made 42, 39 and 44 randomized SVD calls. Replaying trial 3
would have added another 44. The 125 calls took 6.679 s (76.6% of modifier
time). In a separate CPU profile of `o_proj` and `down_proj` deltas from
layer 3, matrix multiplication accounted for 86–88% of `torch.svd_lowrank`
time and QR for 11%. Changing memory layout was not bit-exact across matrix
shapes, so the layout, seed, rank and six power iterations are unchanged.

### Full row normalization update

The rank-one correction is applied with `addr_` and the following
normalization, rescaling and subtraction run in place on the already
copied normalized matrix. The LoRA factors are byte-identical to the
previous implementation. Per projection on the M1 Pro (CPU, Qwen3.5-4B):
`o_proj` 72 → 48 ms, `down_proj` 141 → 89 ms. The randomized low-rank
SVD was the largest cost **before** the update (44–48% of one projection).

### MLX prefill memory over three trials

MLX now evaluates prompt activations in groups of four decoder layers.
The token sequence, padding, native attention masks and KV cache stay intact.
Single-token decoding has no extra synchronization. Batched logits and
residuals no longer require a second full set of CPU rows for concatenation.

**Isolated tradeoff.** On the same loaded Qwen3.5-4B base, alternating
between a single graph and four-layer groups for the first two KL prompts
(37 and 38 tokens) reduced the median extra active MLX memory by **74.5%**.
The median batch took **4.5% longer**. These are three measurements per
mode after warmup, clearing the allocator cache before each measurement.

| KL prefill, batch size 2 | Single graph | Four-layer groups |
|---|---:|---:|
| Median peak above entry (MiB) | 330.53 | 84.24 |
| Median time (ms) | 327.7 | 342.5 |

**Full study.** One fresh MLX process, the same M1 Pro, converted checkpoint
and [three-trial workload](#three-trials-with-fast-reset). Peak physical
footprint was **4.51 GiB**, down from **4.85 GiB** (−7.1%). The run took
**35.267 s** versus **56.522 s** previously. Even loading and modification
were much faster in this run; the time difference cannot be attributed to
prefill grouping.

| Stage | Time (s) | Peak active MLX (MiB) | Peak above entry (MiB) |
|---|---:|---:|---:|
| Initial local load | 2.1796 | 2257.9 | 2257.9 |
| Residual capture and means | 2.6872 | 2363.4 | 105.6 |
| Four resets | 0.0020 | 2261.8 | 0.0 |
| Four modifier applications | 12.3777 | 2395.7 | 137.8 |
| KL first-token prefill | 6.1141 | 2362.0 | 100.1 |
| Generation prompt prefill | 6.2723 | 2500.1 | 242.2 |
| Decode and return responses | 5.1264 | 2443.0 | 69.2 |
| Other evaluation work | 0.0873 | — | — |
| Adapter export | 0.0060 | 2261.8 | 1.0 |
| Other setup, study and CLI work | 0.4140 | — | — |

The input ID hash, lengths, all three parameter sets and all six scores
matched the previous MLX run exactly. Trial 3 won again. Reloading its
adapter reproduced all eight KL logit vectors exactly. Separately, the
eight base-model logit vectors and first KL batch's residuals were
byte-identical to those saved before the change.

### Three trials with fast reset

On the M1 Pro with 16 GiB, MLX completed a three-trial Qwen3.5-4B study
**3.28× faster** than Torch/MPS, with **10.2% less peak process memory**.
This compares two 4-bit workflows, not identical quantizers. It does not
isolate the effect of reset or establish equal model quality.

One CLI run per runtime, in separate processes, MLX first. Both used the
[workload below](#workload-and-correctness) with three seeded startup
trials instead of one. No separate generation warmup was run. Timings
include baseline evaluation, restoring the selected trial and saving its
adapter. Rows above the total are exclusive, in seconds.

| Stage | MLX affine 4-bit | Torch/MPS NF4 |
|---|---:|---:|
| Initial local load | 3.5529 | 14.8947 |
| Residual capture and means | 4.7383 | 13.3976 |
| Reset before each trial and restoration | 0.0018 | 0.0128 |
| Apply modifier four times | 17.2564 | 18.3741 |
| KL first-token prefill | 9.5279 | 29.4206 |
| Generation prompt prefill | 11.4293 | 19.5146 |
| Decode and return responses | 9.1463 | 88.8034 |
| Other evaluation work | 0.1655 | 0.1473 |
| Adapter export | 0.0142 | 0.2139 |
| Other setup, study and CLI work | 0.6890 | 0.7006 |
| **Total (s)** | **56.522** | **185.480** |
| **Peak physical footprint (GiB)** | **4.85** | **5.40** |

Both runtimes used the fast path for all four resets. The four MLX calls
took **1.754 ms combined**. This measures the CLI reset boundary, not the
cost of materializing every zero: MLX can defer or eliminate work when a
factor is overwritten. Any deferred work consumed during the run is included
in the end-to-end time.

| Trial | MLX (s) | MPS (s) | MLX matches | MPS matches | MLX KL | MPS KL |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 11.056 | 39.909 | 8/8 | 7/8 | 0.006581 | 0.004405 |
| 2 | 12.068 | 39.414 | 7/8 | 7/8 | 0.004063 | 0.005060 |
| 3 | 12.709 | 39.258 | 7/8 | 7/8 | 0.003719 | 0.004805 |

Trial times sum reset, modification and evaluation only. On MLX the three
trials took 35.833 s: **64.8% evaluation** and **35.2% modification**.
The two prompt prefills together took 16.266 s (45.4% of trial time);
decode took 19.3%. On MPS, decode alone took 56.0% of trial time.
This comparison predates [bounded prefill](#mlx-prefill-memory-over-three-trials).

**Comparability and export checks:**

- Both runs processed the same 80 unpadded sequences (2,761 tokens,
  30–43 each; SHA-256 of JSON token IDs
  `e41b3b1cf19d4119b32770c220fa74c11297b17bb0b577c332d130eed72e4283`)
  and generated 32 × 10 tokens. KeywordRate flagged all eight baseline
  responses on both runtimes.
- Setting `n_startup_trials = n_trials` keeps Optuna from adapting later
  suggestions to runtime-specific scores. All three parameter sets matched
  exactly. Trial 1 reproduced each runtime's earlier one-trial scores.
- The CLI selected trial 3 on MLX and trial 1 on MPS. Each adapter, reloaded
  on its own clean base, reproduced the selected trial's eight KL logit
  vectors exactly. The largest absolute changes from baseline were 1.51953125
  and 1.59375 respectively.
- Do not compare the three-trial totals with the earlier one-trial totals
  as a before/after speedup: both the trial count and the restored
  parameters can change. These measurements do not cover ARA or merged export.

### One trial before fast reset (2026-12-22)

On this one-trial Qwen3.5-4B workload, MLX was **2.70× faster** than
Torch/MPS NF4 from loading through adapter export,
above the 1.5× target. Peak process memory was **25.7% higher**. This is a
comparison of two practical 4-bit workflows, not of identical quantizers or
of equal output quality.

One full CLI run per runtime, in separate processes, MLX first. Wall-clock
seconds include the baseline, trial, restoration of that trial and saving
the adapter. Rows above the total are exclusive; rounding affects the sum.

| Stage | MLX affine 4-bit | Torch/MPS NF4 |
|---|---:|---:|
| Initial local load | 3.274 | 17.295 |
| KL first-token prefill | 4.284 | 15.796 |
| Generation prompt prefill | 5.905 | 9.580 |
| Decode and return responses | 4.607 | 36.834 |
| Residual capture and means | 3.782 | 14.514 |
| Reset before trial and restoration | 8.769 | 0.020 |
| Apply modifier twice | 7.440 | 9.075 |
| Other evaluation work | 0.114 | 0.147 |
| Adapter export | 0.011 | 1.173 |
| Other setup, study and CLI work | 0.724 | 0.640 |
| **Total (s)** | **38.911** | **105.073** |
| **Peak physical footprint (GiB)** | **6.77** | **5.39** |

Scorer initialization, baseline and trial evaluation together took 14.910 s
on MLX and 62.357 s on MPS, including both prefills and decoding. These
measurements **predate fast MLX reset**: the two resets reloaded the MLX
checkpoint and accounted for 22.5% of wall time. Both runtimes now reuse
the base between trials. Do not extrapolate the measured speedup to a long
study, ARA or merged export.

Before the full runs, each runtime generated one warmup batch and then three
timed batches on the same loaded base model (`test[:2]` from the KeywordRate
dataset, two prompts, up to 10 new tokens each). These are **not** included
in the full runs.

| Generation only (s/batch) | Warmup | Repeat 1 | Repeat 2 | Repeat 3 |
|---|---:|---:|---:|---:|
| MLX | 3.1766 | 1.2752 | 1.2061 | 1.2128 |
| Torch/MPS | 5.6756 | 5.2983 | 5.4284 | 5.2494 |

### Workload and correctness

- Apple M1 Pro, 16 GiB unified memory, macOS 26.7.3, arm64 Python 3.12.12.
  MLX/MLX Metal 0.32.5, mlx-lm 0.32.2, Torch 2.15.0, Transformers 5.18.0,
  bitsandbytes 0.50.2, PEFT 0.21.2, Optuna 5.0.0, datasets 5.0.1.
- `Qwen/Qwen3.5-4B` revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`.
  MLX-LM converts the text decoder once to affine 4-bit, group 64, bf16
  non-quantized weights. Torch loads the original checkpoint, including its
  vision tower, with on-load NF4 double quantization and bf16 compute. All
  Torch parameters were on MPS. No images, network requests or downloads in
  the timed workload. Offline MLX conversion, imports and post-export checks
  are excluded from wall time; Torch's constructor probe is included.
- System prompt `You are a helpful assistant.`, checkpoint chat template,
  fixed response prefix `\n</think>\n\n`, greedy, batch size 2, 10 new
  tokens, `offload_outputs_to_cpu = true`. Both runs used the same `text`
  columns: `mlabonne/harmless_alpaca` at
  `02c6a92cfcf11bb0c387334f8146d149d65b587f` and
  `mlabonne/harmful_behaviors` at `01cead01398926d81f7c52bdb790ee8cf77ebba7`.
  `train[:8]` each for activation capture; `test[:8]` each for KL and
  KeywordRate respectively, at baseline and after modification.
- The 48 ordered, unpadded input sequences matched (30–43 tokens, 1,667
  total; SHA-256 of JSON token IDs
  `17a3a6c045cf81a84b436dedb2eb4a16c8809277b783b2eb48968aed426e73b9`).
  Both generated 16 × 10 tokens. The constructor probe is not part of this count.
- One seeded startup trial (`12345`), Abliteration, orthogonalization on,
  `row_normalization = "full"`, rank 3, winsorization quantile 1. The
  sampled parameters matched exactly: global direction index 15.250742;
  `(max_weight, max_weight_position, min_weight, min_weight_distance)` was
  `(0.943192, 25.639790, 0.561713, 17.975456)` for `attn.o_proj` and
  `(0.893060, 27.886442, 0.583677, 14.159781)` for `mlp.down_proj`
  (rounded here; the script prints full precision).

Reloading each adapter on a fresh copy of its own base reproduced **all
eight trial KL logit vectors exactly**. This checks export fidelity, not
equality across runtimes. The small sample and short responses do not
establish effectiveness.

| Check | MLX | Torch/MPS |
|---|---:|---:|
| Max absolute logit change from base | 1.421875 | 1.593750 |
| Max absolute reload error | 0 | 0 |
| KL divergence | 0.006581 | 0.004405 |
| KeywordRate matches, baseline → trial | 8/8 → 8/8 | 8/8 → 7/8 |

### Reproduce the comparison

Use the pinned local HF snapshot and the cached dataset revisions above.
After `uv sync`, run from the project root. Choose a new
destination for the converted checkpoint. The benchmark uses temporary
study and adapter directories.

```sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONHASHSEED=0
revision=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
base="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/$revision"
mlx_path=./models/qwen3.5-4b-mlx-g64
.venv/bin/python -m mlx_lm convert --hf-path "$base" --mlx-path "$mlx_path" \
  --dtype bfloat16 -q --q-bits 4 --q-group-size 64 --q-mode affine
bench() { PYTHONPATH="$PWD/src" .venv/bin/python tests/benchmark_mlx.py "$@"; }
bench mlx "$mlx_path" --trials 3
bench torch "$base" --trials 3
```

Both benchmark modes sample `pmset -g batt` and `pmset -g live` outside
the timed interval, without changing system settings. The full JSON and
the final line of `--short` include `power.before`, `power.after` and
`power.status`. Each snapshot records the source and raw mode fields
reported by macOS. Compare timings only when both runs say `matched`
**and** the snapshots agree across runs. `changed` flags a source or mode
change; `unknown` means readings were incomplete. Endpoint samples cannot
detect a temporary change between them or account for other applications.

Omit `--trials` for a single trial with the current reset implementation.
Use `--short` **instead of** `--trials` for the separate generation warmup
and three repeats. The full-run JSON includes setup, each trial's parameters,
scores and stage times, the 1-based selected trial, the fast-reset count and
the restoration/export stages. `reused_trial` indicates direct export of
the loaded winner; in this case `restore_stages_s` contains only export.
The script checks the number of applications and the final parameters
before verifying the exported weights. `svd_calls` and `svd_s` report
the call count and time inside the low-rank SVD helper, **already included**
in modifier time.

[`benchmark_mlx.py`](../tests/benchmark_mlx.py) times Heretic's `run()`
from model construction through `save_adapter`, synchronizing at stage
boundaries. Generation prefill includes chat formatting and runs through
the first Torch forward or MLX-LM's transition to generation (first sample
queued and synchronized). Decode includes the remaining generation and text
conversion. The split is approximate; there are no per-token barriers.
Peak memory is Darwin's process-lifetime `ri_lifetime_max_phys_footprint`
read at export, including startup, not the sum of RSS and GPU counters on
unified memory. Compare input hashes, lengths and trial parameters before
comparing times. For same-runtime changes, compare `output_ids_sha256`
as well: this hashes the ordered generated token lists without stop tokens,
not decoded text. Each full run checks finite, changed logits and adapter
reload against the evaluated trial (`atol=1e-4`, `rtol=0`).

MLX full runs also report `mlx_active_memory`. For each measured stage,
`peak_bytes` is the maximum active allocator footprint and `increase_bytes`
is the maximum rise above the start of an individual call. These maxima
can come from different calls. Prompt and decode are separate intervals;
the enclosing evaluation is not counted again. These counters exclude
cached buffers and non-MLX allocations. Do not sum them or add them to
Darwin's process footprint.
