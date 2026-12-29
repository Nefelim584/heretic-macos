# Heretic (Apple Silicon / MLX Fork)

Training-free language model modification — remove refusals, reduce slop or sycophancy, and steer tone or response length without fine-tuning, powered by Optuna optimization over pluggable modifiers and scorers.

> Actively maintained fork of [Heretic](https://github.com/p-e-w/heretic) by Philipp Emanuel Weidmann (upstream is archived; see the [original upstream README](https://github.com/p-e-w/heretic/blob/main/README.md)). Detailed guides, modifier math, and platform notes live in [REFERENCE.md](REFERENCE.md).

## What This Fork Adds

- **Native Apple Silicon MLX runtime (`runtime = "mlx"`)**: default on Apple Silicon with arm64 Python 3.11+. Runs directly on pre-quantized 4-bit MLX checkpoints (`mlx-lm`) with layer-wise activation capture, direct KV-cache prefill handoff, fast in-place LoRA reset between trials, exact adapter export, and low-memory layer-by-layer quantized merge.
- **MLX-native GPU ARA solver**: runs L-BFGS (`strong_wolfe`) directly on Metal over packed 4-bit projections (dense and `SwitchGLU` MoE) without materializing dense weights.
- **Hardened `ARA` modifier**: fixes row-norm drift via explicit relative row-norm penalties (`row_norm_mode = "penalty"` / `"reproject"`), prevents L-BFGS divergence with bounded bad-cluster repulsion (`overcorrection_mode = "hinge"` / `"triplet"` / `"cosine"`), and adds per-component steering weights, optional rank-0 bias optimization (`optimize_bias`), and post-hoc SVD adapter compression (`svd_energy_threshold`).
- **Upgraded `SVDAbliteration` modifier**: multi-directional SVD abliteration (fixed `k` or per-layer `k = "auto"`) with exact rank-`k` oblique LEACE/Mahalanobis whitening, biprojection against the harmless mean, activation winsorization, ridge-damped singular values, per-component `bell` / Fisher-`separability` layer weighting, bias projection, post-sublayer RMSNorm folding (Gemma 2/3, OLMo 2), and `full_normalization_extra_rank` LoRA sizing. Reaches Pareto parity with `ARA` at 6–50x smaller adapters and zero NaN trials.
- **Backend abstraction & macOS PyTorch/MPS support**: clean Torch/MLX runtime boundary, `bitsandbytes` 4-bit support on MPS (`--runtime torch`), and deterministic `SHA256SUMS.macos` / `SHA256SUMS.mlx` reproducibility verification.

## Quick Start

Install from source (the PyPI package `heretic-llm` tracks archived upstream, not this fork):

```sh
pip install "git+https://github.com/Nefelim584/heretic-macos.git"
```

Or from a local clone with `uv`:

```sh
uv sync
```

### Apple Silicon (MLX — default on arm64 Python 3.11+)

Pass a pre-quantized MLX checkpoint (for example from `mlx-community`) or convert one with `mlx-lm`:

```sh
mlx_lm.convert \
  --hf-path Qwen/Qwen3-4B-Instruct-2507 \
  --mlx-path ./models/qwen3-4b-mlx-4bit \
  -q --q-bits 4 --q-group-size 64

heretic ./models/qwen3-4b-mlx-4bit
```

Keep `quantization = "none"` for MLX (quantization comes from the checkpoint). Heretic never converts checkpoints on the fly or silently falls back to Torch.

### PyTorch (CUDA, CPU, or macOS MPS)

```sh
heretic --runtime torch Qwen/Qwen3-4B-Instruct-2507
```

Set `quantization = "bnb_4bit"` in your config for 4-bit processing on CUDA or macOS/MPS (macOS 14+, PyTorch 2.6+, `bitsandbytes` 0.50+).

### Configuration Presets

Heretic reads `./config.toml` by default or the path in `HERETIC_CONFIG_FILE`. Ready-to-use configs in this repo:

| Config | Purpose |
|---|---|
| [`config.default.toml`](config.default.toml) | Default refusal suppression (`ARA`, full option reference) |
| [`config.mlx.toml`](config.mlx.toml) | Apple Silicon MLX template |
| [`config.macos.toml`](config.macos.toml) | Apple Silicon PyTorch/MPS (`bnb_4bit`) template |
| [`config.classifier.toml`](config.classifier.toml) | Refusal suppression scored by `BERTClassifier` |
| [`config.noslop.toml`](config.noslop.toml) / [`config.nosyco.toml`](config.nosyco.toml) | Reduce slop / reduce sycophancy |
| [`config.nohumor.toml`](config.nohumor.toml) / [`config.emotions.toml`](config.emotions.toml) / [`config.terse.toml`](config.terse.toml) | Reduce humor / alter tone / shorten responses |

> Configurations from Heretic 1.x are incompatible with 2.x; see [REFERENCE.md#migrating-from-heretic-1x-to-2x](REFERENCE.md#migrating-from-heretic-1x-to-2x).

## Built-in Modifiers & Scorers

| Modifier | Method | Best for |
|---|---|---|
| **`ARA`** *(default)* | L-BFGS LoRA optimization with hinge repulsion & row-norm penalty | Highest overall refusal-vs-KL quality across dense and MoE models |
| **`SVDAbliteration`** | Multi-directional SVD with oblique LEACE whitening, biprojection & separability/bell layer weighting | Pareto-competitive quality with 6–50x smaller adapters, faster runs, zero NaN trials |
| **`Abliteration`** | Classic rank-1 projected / MPOA directional ablation | Fastest low-KL baseline |

Recommended `SVDAbliteration` search setup (`config.toml`):

```toml
modifiers = [{ plugin = "heretic.modifiers.svd_abliteration.SVDAbliteration" }]
n_trials = 20

[modifier.SVDAbliteration]
search = true
k = [1, 8]
whitening = true
projection_mode = "oblique"
layer_weighting = "separability"
row_normalization = "pre"
```

Built-in scorers: `KLDivergence`, `KeywordRate`, `BERTClassifier`, `ResponseLength`, and `BenchmarkScore` (Torch-only, `lm-eval`). Custom modifiers and scorers can be loaded without modifying the package via `module.path.Class` or `path/to/file.py:Class`.

## Apple Silicon Memory Guide (4-bit)

| Unified memory | Comfortable | Possible with tight `max_memory` |
|---:|---:|---:|
| 16 GB | up to ~4B | up to ~8B |
| 32 GB | up to ~14B | up to ~24B |
| 64 GB | up to ~30B | up to ~50B |

## Further Reading

- **[REFERENCE.md](REFERENCE.md)** — MLX & MPS runtime constraints, export/reload formats, full `ARA` & `SVDAbliteration` options and benchmark summary, reproducibility (`--reproduce` / Grimoire), v1->v2 migration, and running tests.
- **[Original upstream Heretic README](https://github.com/p-e-w/heretic/blob/main/README.md)** — upstream background, community links, and design history.

## Citation & License

If you use Heretic in research, please cite upstream Heretic:

```bibtex
@misc{heretic,
  author = {Weidmann, Philipp Emanuel},
  title = {Heretic: Training-free language model modification},
  year = {2025},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/p-e-w/heretic}}
}
```

Licensed under **AGPL-3.0-or-later** (see [LICENSE](LICENSE)). Copyright (C) 2025-2026 Philipp Emanuel Weidmann and contributors.
