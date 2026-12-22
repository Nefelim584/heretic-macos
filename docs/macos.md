# Running Heretic on macOS (Apple Silicon / Metal)

Heretic uses PyTorch's Metal Performance Shaders (MPS) backend by default for
local GPU acceleration on Apple Silicon. An opt-in MLX runtime (`runtime = "mlx"`)
is also available for pre-quantized MLX checkpoints — see [`docs/mlx.md`](mlx.md)
and [`config.mlx.toml`](../config.mlx.toml). This page covers the default
PyTorch/MPS setup and the most common failure modes.

## Requirements

- Apple Silicon Mac (M1/M2/M3/M4 or newer) with an **arm64** Python.
- macOS 14 or newer for the current PyTorch and bitsandbytes arm64 wheels.
- PyTorch 2.6 or newer. The standard macOS wheel includes MPS; no CUDA toolkit
  is needed.
- bitsandbytes 0.50 or newer for `quantization = "bnb_4bit"`.
- Python 3.10 or newer.

Intel Macs are not supported for GPU acceleration. PyTorch MPS is Apple Silicon
only, and the current bitsandbytes macOS wheel is arm64-only. CPU-only execution
is possible in principle but is too slow for practical model modification.

## Recommended configuration

Start from [`config.macos.toml`](../config.macos.toml), rename it to `config.toml`
in the working directory, and adjust it to your machine:

```toml
quantization = "bnb_4bit"
device_map = "auto"
offload_outputs_to_cpu = true

# Optional: cap Metal's working set (the default is ~90% of the recommended size).
# max_memory = { mps = "10GB" }
```

Heretic detects MPS automatically. A 16 GB Mac should generally use 4-bit
quantization above roughly 4B parameters.

## Approximate model sizes with 4-bit quantization

These are practical ranges, not hard limits. Heretic keeps some analysis tensors
and optimizer state in memory, so it needs more headroom than plain inference.

| Unified memory | Comfortable | Possible with tight `max_memory` |
|---:|---:|---:|
| 16 GB | up to ~4B | up to ~8B |
| 32 GB | up to ~14B | up to ~24B |
| 64 GB | up to ~30B | up to ~50B |

Batches, response length, and the number of prompts also affect peak memory.
Heretic benchmarks batch sizes at startup and should back off when it hits an
allocation failure.

## bf16 and synchronous weight loading

Full bf16 weights can run on MPS, but a 4B model is already ~8.7 GiB, leaving
little headroom on a 16 GB Mac. Heretic therefore defaults to 4-bit in
`config.macos.toml`.

PyTorch 2.15.0 fixed the unsynchronized Metal kernel cache that made concurrent
MPS copy/cast crash. On older versions, Heretic sets
`HF_DEACTIVATE_ASYNC_LOAD=1` before loading. Transformers otherwise copies
weights through a thread pool; concurrent MPS copy/cast could segfault inside
`copy_cast_kernel_mps`. With PyTorch 2.15+ the normal asynchronous loader is
safe and is used.

## Checking that MPS is selected

```sh
python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
```

Heretic prints the detected accelerator and its recommended working set at
startup. If it says all weights are on CPU while MPS is available, check:

1. You are running an **arm64** Python, not a Rosetta/x86_64 translation:

   ```sh
   python -c "import platform; print(platform.machine())"
   ```

   It should print `arm64`.

2. PyTorch reports MPS as available (see above).
3. `device_map` is not explicitly set to `"cpu"`.
4. Other applications are not using most of the unified memory.

## Troubleshooting

### MPS is available but the model loads on CPU

Accelerate falls back to CPU when its memory budget is exhausted. Heretic uses
~90% of `torch.mps.recommended_max_memory()` by default, but you can cap it more
aggressively or free memory:

- close memory-hungry applications (browsers, Docker, other Python processes);
- enable `quantization = "bnb_4bit"`;
- set `max_memory = { mps = "10GB" }` (adjust to your machine);
- keep `device_map = "auto"` or set it to `"mps"`.

A warning is printed when every parameter ends up on CPU even though MPS is
available.

### Out of memory during startup or batch-size detection

- Reduce `max_batch_size`.
- Use 4-bit quantization.
- Set a smaller `max_memory` so Accelerate does not overcommit.
- Close other GPU-using applications. On unified memory, regular RAM pressure
  and Metal pressure are coupled.

### bitsandbytes behaves differently on older macOS

bitsandbytes 0.50+ uses Metal kernels on macOS 26 and newer. On macOS 14/15 it
uses a PyTorch fallback for some 4-bit operations: this saves memory but may be
slower for single-token decode. If performance is poor, try a non-quantized
float16/bfloat16 model that fits, or upgrade macOS.

### Unsupported Metal operations

Some models use operators that PyTorch has not implemented for MPS. You can opt
into PyTorch's CPU fallback:

```sh
PYTORCH_ENABLE_MPS_FALLBACK=1 heretic ...
```

Fallback operations run on CPU and can be significantly slower, especially if
they are on the hot path. Use this as a compatibility escape hatch, not as a
default.

### SVD / optimization appears slow

Abliteration with `row_normalization = "full"` performs randomized low-rank SVD
for every modified module. Heretic runs these decompositions on CPU on MPS
because PyTorch's MPS fallback path is much slower. Large models still take
time; this is expected.

If you need a faster, lower-quality ablation, `row_normalization = "pre"` avoids
the SVD but does not preserve row magnitudes.

### Sleep, thermal throttling, and background load

macOS may throttle or suspend long-running GPU work when the machine sleeps.
Keep the Mac plugged in and prevent idle sleep for long runs, for example:

```sh
caffeinate -dimsu heretic ...
```

Sustained loads can also thermally throttle. Check Activity Monitor for other
processes using the GPU/CPU.

## Merging and exporting

Merging a 4-bit model into full weights reloads the base model in full precision
on CPU. On a 16 GB Mac this can exhaust system RAM, especially for 7B+ models.
For quantized runs, prefer exporting the LoRA adapter and merging later on a
machine with more memory.

## Limitations

- No CUDA/NVIDIA support on macOS.
- No multi-GPU MPS support; Apple Silicon exposes one Metal device.
- Intel Macs and x86_64 Python are not supported for GPU acceleration.
- MPS numeric behavior is not byte-identical to CUDA; per-platform
  reproducibility hashes are expected.

## Implementation notes

- Backend detection and policies live in `src/heretic/backends/`.
- `mps.py` implements Apple Silicon policies, memory reporting, and diagnostics.
- `ops.py` keeps `float64` accumulation and randomized SVD off the slow MPS
  fallback path where needed.
- `drivers.py` owns macOS/Apple Silicon and other platform driver detection.
- Device-specific code is intentionally confined to `src/heretic/backends/`;
  `tests/test_backend_boundary.py` enforces this.

### FP8 checkpoints

Transformers cannot dequantize FP8 checkpoints directly on MPS. Heretic detects
FP8 quantization metadata and loads those checkpoints on CPU first, dequantizes
them to bfloat16/float16, then moves the model to MPS. This temporarily needs
enough system RAM for the dequantized weights, so FP8 checkpoints are heavier to
load than ordinary bf16 checkpoints.
