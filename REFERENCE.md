# Heretic Technical Reference

Companion reference to [README.md](README.md). Covers Apple Silicon MLX and PyTorch/MPS details, modifier tuning, reproducibility, v1->v2 migration, and local testing. For upstream background and community links, see the [original upstream Heretic README](https://github.com/p-e-w/heretic/blob/main/README.md).

---

## 1. Apple Silicon: MLX Runtime

`runtime = "mlx"` is the default on Apple Silicon with arm64 Python 3.11+ (`runtime = "torch"` elsewhere). There is no `runtime = "auto"`, no on-the-fly weight conversion, and no silent fallback to Torch.

### Requirements & Checkpoints

- Apple Silicon Mac (`arm64` Python >= 3.11) with a working Metal GPU (`mlx.core.metal.is_available() == True`; virtualized VMs without Metal are rejected before loading).
- `mlx>=0.32.2` and `mlx-lm>=0.32.2` (installed automatically via `uv sync` or `pip install` on supported macOS arm64 environments).
- Keep `quantization = "none"` in config; `quantization = "bnb_4bit"` is Torch-only and rejected on MLX.
- Checkpoints must load directly with `mlx_lm.load(model, revision=model_commit)`.
- Verified architectures: dense decoders (`Qwen2`, `Llama-3.2` including non-zero bias, `Seed-OSS`), `Qwen3.5` hybrid text layers, and `SwitchGLU` MoE (`Qwen2Moe`, synthetic bf16/4-bit verified). Text inputs only.

### Plugin Compatibility on MLX

| Component | Status | Notes |
|---|---|---|
| `ARA` | Supported | Metal-native L-BFGS on packed 4-bit projections (>= 524,288 elements, dense & `QuantizedSwitchLinear`); CPU Torch solver for smaller matrices |
| `SVDAbliteration` | Supported | Full feature set (fixed/`auto` `k`, oblique/orthogonal whitening, Optuna search) |
| `Abliteration` | Supported | Rank-1 (`none`/`pre`) and randomized `svd_lowrank` (`full`) |
| `KLDivergence`, `KeywordRate`, `ResponseLength`, `BERTClassifier` | Supported | `BERTClassifier` scores text via Torch alongside MLX |
| `BenchmarkScore` / interactive `lm-eval` menu | Torch-only | Rejected on MLX; use `--runtime torch` |
| Third-party plugins | Opt-in | Must declare `"mlx"` in `supported_runtimes` |

### Export & Reload in MLX-LM

- **LoRA adapter (`export_strategy = "adapter"`, recommended for exact fidelity):** writes `adapters.safetensors` and `adapter_config.json` (`scale = 1.0`). Reloads with zero re-quantization error:

  ```sh
  mlx_lm.generate --model ./models/qwen3-4b-mlx-4bit --adapter-path ./out-adapter --prompt "Hello"
  ```

- **Merged checkpoint (`export_strategy = "merge"`):** fuses one projection at a time and re-quantizes back to the base checkpoint's `(bits, group_size, mode)` so peak memory scales with a single layer rather than a full bf16 copy:

  ```sh
  mlx_lm.generate --model ./out-merged --prompt "Hello"
  ```

> Exported MLX 4-bit `.safetensors` use MLX's packed affine layout (`format = "mlx"`) and are verified for **MLX-LM** reload, not Transformers or GGUF tools directly.

### Trial Reuse

All built-in modifiers reset LoRA adapters in place between trials without reloading the base model. Selecting the last evaluated trial on MLX reuses the loaded adapter directly; merged exports mutate base weights and reload on the next reset.

---

## 2. Apple Silicon: PyTorch/MPS Runtime

Use `heretic --runtime torch MODEL` or start from [`config.macos.toml`](config.macos.toml) when you need Transformers, `bnb_4bit`, or `lm-eval`.

- **Requirements:** Apple Silicon (`arm64` Python >= 3.10), macOS 14+, PyTorch 2.6+, `bitsandbytes` 0.50+ (`bnb_4bit` uses Metal kernels on macOS 26+ and PyTorch fallback on older macOS).
- **Verify arm64 + MPS:**

  ```sh
  python -c "import platform, torch; print(platform.machine(), torch.__version__, torch.backends.mps.is_available())"
  ```

- **Memory & merging:** Heretic targets ~90% of Metal's recommended working set when `max_memory` is unset (override via `max_memory = { mps = "10GB" }`). Merging a 4-bit Torch model reloads base weights in full precision on CPU and can exhaust a 16 GB Mac; prefer `export_strategy = "adapter"`.
- **Unsupported ops fallback:** `PYTORCH_ENABLE_MPS_FALLBACK=1 heretic --runtime torch MODEL`.
- **Older PyTorch (< 2.15):** Heretic automatically sets `HF_DEACTIVATE_ASYNC_LOAD=1` to avoid concurrent MPS copy/cast races.

---

## 3. Modifiers Reference

### `ARA` (Default)

Arbitrary-Rank Ablation optimizes LoRA factors $B A$ per projection with L-BFGS (`strong_wolfe`) using kNN distances between modified outputs and good/bad reference clusters (`src/heretic/modifiers/ara.py`). Key settings under `[modifier.ARA]`:

- `preserve_row_magnitudes = true` and `row_norm_mode`:
  - `"penalty"` *(default)*: explicit relative row-norm deviation penalty in the objective (`row_norm_penalty_weight = 0.1`), keeping training loss exact with inference.
  - `"reproject"`: row-normalized objective followed by post-L-BFGS rank-$r$ SVD reprojection (MPOA-style).
  - `"loss_only"`: legacy behavior kept for reproduction.
- `overcorrection_mode`:
  - `"hinge"` *(default)*: smooth cap on bad-cluster repulsion at $1.5\times$ reference distance (eliminates L-BFGS divergence and NaNs).
  - `"triplet"` / `"cosine"` / `"unbounded"` (legacy).
- `optimize_component_weights = false` (or fixed `component_weights = { "attn.o_proj" = 1.0, "mlp.down_proj" = 1.0 }`): separate steering strength per component, allowing MLP to clamp to `0`.
- `optimize_bias = false`: jointly optimizes rank-0 bias deltas $\Delta b$ (requires `export_strategy = "merge"` on MLX).
- `svd_energy_threshold = 1.0`: set `< 1.0` (e.g. `0.99`) for exact post-hoc SVD truncation of each $B A$ to export a smaller adapter.
- `lora_rank = 50`, `n_optimization_steps = 5`, `learning_rate = 1.0`, `max_iter = 20`, `history_size = 10`.

### `SVDAbliteration`

Multi-directional subspace ablation (`src/heretic/modifiers/svd_abliteration.py`) supporting fixed single-trial runs and Optuna hyperparameter search.

**Fixed single-trial configuration:**

```toml
modifiers = [{ plugin = "heretic.modifiers.svd_abliteration.SVDAbliteration" }]
n_trials = 1

[modifier.SVDAbliteration]
k = 2
weight = 1.0
row_normalization = "none"
```

**Core options under `[modifier.SVDAbliteration]`:**

- **Subspace rank (`k`):** positive integer, `[low, high]` range, or `"auto"` (`energy_threshold`, default `[0.5, 0.99]`; `k_max`, default `[1, 8]`). Auto-rank selects per-layer $k_\ell$ against total spectrum energy $\|D\|_F^2$ with tie-block protection (`threshold`, `tie_expanded`, `tie_capped`, `k_max`, `numerical_rank`, `zero_signal`).
- **Biprojection & winsorization:** `orthogonalize_direction = true` projects the extracted subspace orthogonal to the mean good-prompt residual $\mu$ (in whitened coordinates $M^{-1/2}\mu$ when oblique whitening is active). `winsorization_quantile` (default `1.0`, disabled) symmetrically clamps outlier activations before SVD and covariance estimation.
- **Whitening & oblique LEACE projection:** `whitening = true` builds $M = C + \alpha \operatorname{tr}(C) I / d$ from centered good residuals via thin CPU SVD (`whitening_regularization`, default `[1e-3, 0.5]` log-scale in search).
  - `projection_mode = "oblique"` *(default when whitening)*: exact rank-$k$ LEACE projector $\Delta W = -w (M^{1/2} V_k)(M^{-1/2} V_k)^\top W$ without forming a $d \times d$ matrix.
  - `projection_mode = "orthogonal"`: Euclidean QR basis of $M^{1/2} V_k$.
- **Singular-value ridge damping:** `direction_regularization` (default `0.0`; positive scalar or `[low, high]`) scales singular directions by $d_i = \tilde{\sigma}_i^2 (1 + \lambda) / (\tilde{\sigma}_i^2 + \lambda)$.
- **Layer weighting (`layer_weighting`):**
  - `"bell"` *(default when `search = true`)*: per-component bell curves (`attn.o_proj`, `mlp.down_proj` with MLP clamp to `0`).
  - `"separability"`: scale-invariant Fisher/Cohen's $d$ layer weights controlled by `separability_power` (`[0.25, 1.5]`), `separability_threshold` (`0.0`), and per-component scales.
  - `"uniform"` *(default when `search = false`)*: flat `weight` over `[start_layer_index, end_layer_index)`.
- **Row normalization & LoRA rank:**
  - `"none"` and `"pre"` use exact rank $\max_\ell k_\ell$ (zero compression error).
  - `"full"` renormalizes adjusted rows and compresses to rank $\min(\max_\ell k_\ell + \text{full\_normalization\_extra\_rank}, \min(d_{\text{out}}, d_{\text{in}}))$ (default `full_normalization_extra_rank = 2`; legacy `full_normalization_lora_rank` still accepted as an explicit override).
- **Bias & post-sublayer RMSNorms:** `project_bias = true` projects linear biases (requires `export_strategy = "merge"` on MLX); `fold_post_norms = true` folds sandwich post-sublayer RMSNorms (Gemma 2/3, OLMo 2, accounting for `GemmaRMSNorm`'s `1 + weight` offset) during projection.
- **Caching:** Activations are extracted once on CPU; per-layer SVDs use an instance-local 64 MiB LRU cache keyed by activation fingerprint, layer, and regularization.

**4-bit MLX Quality Summary (3 seeds, 8 trials, disjoint `test[40:104]` split):**

| Model | Modifier | Median Test Refusal | Median Test KL | Median Adapter |
|---|---|---:|---:|---:|
| `Llama-3.2-1B-Instruct` | `Abliteration` | 0.188 | 0.0471 | 1.32 MiB |
| `Llama-3.2-1B-Instruct` | `ARA` (`hinge` + `penalty`) | **0.016** | 0.0788 | 21.88 MiB |
| `Llama-3.2-1B-Instruct` | `SVDAbliteration` (`oblique`, `pre`, `separability`) | 0.047 | **0.0313** | **0.44 MiB** |
| `Llama-3.2-1B-Instruct` | `SVDAbliteration` (unwhitened, `full`, `separability`) | **0.016** | 0.0779 | 1.32 MiB |
| `Qwen3.5-4B` | `Abliteration` | 0.422 | **0.0383** | 3.39 MiB |
| `Qwen3.5-4B` | `ARA` (`hinge` + `penalty`) | 0.141 | 0.1270 | 56.27 MiB |
| `Qwen3.5-4B` | `SVDAbliteration` (`oblique`, `pre`, `separability`) | 0.141 | 0.1589 | **9.02 MiB** |
| `Qwen3.5-4B` | `SVDAbliteration` (unwhitened, `full`, `separability`) | **0.125** | 0.2900 | 11.27 MiB |

### `Abliteration`

Classic rank-1 directional ablation (`src/heretic/modifiers/abliteration.py`) with per-component bell-curve layer weights, biprojection (`orthogonalize_direction`), activation winsorization, and `row_normalization` (`"none"`, `"pre"`, `"full"` / MPOA).

---

## 4. Scorers & Custom Plugins

- Inherit from `Scorer` (`src/heretic/scorer.py`) or `Modifier` (`src/heretic/modifier.py`).
- Configure active scorers in the `scorers` list (any number of scorers can be co-optimized, including multiple instances of the same class with different settings).
- Load external plugins via `my.package.MyPlugin` or `path/to/plugin.py:MyPlugin`. To opt into MLX, include `"mlx"` in the plugin's `supported_runtimes`.

---

## 5. Reproducibility & the Heretic Grimoire

When exporting or uploading a model, Heretic can generate a `reproduce/` directory containing human-readable steps and `reproduce.json` (schema v4, recording runtime, checkpoint revision/quantization metadata, packages, and winning trial parameters).

Reproduce a model without repeating Optuna search:

```sh
heretic --reproduce path/to/reproduce.json
```

Mirror public manifests from the [Heretic Grimoire](https://huggingface.co/spaces/heretic-org/Heretic-Grimoire) locally (append-only):

```sh
heretic --collect-reproducibles path/to/target/folder/
```

---

## 6. Migrating from Heretic 1.x to 2.x

Heretic 2.x configurations are not backwards compatible with 1.x:

1. **Remove dropped settings:** `print_residual_geometry`, `plot_residuals`, `residual_plot_*`, `kl_divergence_scale`, `kl_divergence_target`.
2. **Update CoT skipping:** rename `chain_of_thought_skips` to `chain_of_thought_blocks` using `[cot_initializer, cot_finalizer]` pairs.
3. **Move abliteration settings** (`orthogonalize_direction`, `row_normalization`, `full_normalization_lora_rank`, `winsorization_quantile`, `good_prompts`, `bad_prompts`) into `[modifier.Abliteration]`. Note that 2.x defaults to `ARA`; set `modifiers` explicitly to keep using `Abliteration`.
4. **Move refusal evaluation settings** (`print_responses`, `refusal_markers` -> `keyword_markers`, `bad_evaluation_prompts` -> `prompts`) into `[scorer.KeywordRate]`.
5. **Move KL prompts:** rename `[good_evaluation_prompts]` to `[scorer.KLDivergence.prompts]`.

---

## 7. Running Tests

```sh
# Unit tests
uv run pytest

# Torch end-to-end reproducibility hashes
uv run tests/run_tests.py

# MLX end-to-end tests + determinism check (Apple Silicon with Metal)
uv run tests/run_mlx_tests.py --verify-determinism

# Regenerate SHA256SUMS.macos on an Apple Silicon MPS machine
uv run python tests/generate_macos_hashes.py
```

---

## 8. Acknowledgments & References

- Upstream Heretic & ARA: Philipp Emanuel Weidmann ([`p-e-w/heretic`](https://github.com/p-e-w/heretic))
- Directional ablation ("abliteration"): Arditi et al. (2024), *Refusal in Language Models Is Mediated by a Single Direction*; Maxime Labonne
- Projected & norm-preserving biprojected abliteration (MPOA): Jim Lai (2025)
- Oblique linear concept erasure (LEACE): Belrose et al. (2023)
- Ridge-regularized SVD & separability layer weighting (Gabliteration): Gülmez (2025/2026)
