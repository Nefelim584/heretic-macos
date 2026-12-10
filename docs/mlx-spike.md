# MLX spike: Phase 0 results (2026-12-10)

Outcome of the exploratory spike before committing to an MLX runtime for
Heretic. Decision: **go** — build the first vertical slice on the 4-bit MLX
path. Details below so the measurements are not re-litigated later.

## Environment

- Apple M1 Pro, 16 GB unified memory, macOS 26.7.3, arm64 Python 3.12.
- MLX 0.32.5, mlx-lm 0.32.2 (isolated venv; the project lockfile was not
  changed).
- PyTorch 2.15.0 (MPS) and transformers 5.18 from the project environment.

## Correctness

Fixture: a tiny Qwen2 (hidden size 64, 2 layers, float32) built locally with a
fixed seed and a self-contained word-level tokenizer; both runtimes read the
same checkpoint. Reference: transformers on CPU.

| Check | Result |
|---|---|
| Embedding output | max abs diff 0.0 |
| Per-layer residual outputs | max abs diff 1.0–1.4e-4, cos 0.9999997 |
| Final-normed hidden state | max abs diff 4.9e-3, cos 0.9999996 |
| First-token logits | max abs diff 5.8e-4, cos 0.9999995 |
| Greedy generation (8 tokens) | identical token IDs |
| LoRA math vs manual formula | exact (0.0) |
| Adapter save → reload roundtrip | exact (0.0); base weights unchanged |

Notes:

- transformers 5.x semantics: `output_hidden_states[-1]` is the **post-final-norm**
  hidden state, not the pre-norm output of the last decoder layer. Any MLX
  implementation must mirror this to keep residual-stream parity.
- Layer activations can be captured by calling the decoder layers sequentially
  with the causal mask — no full forward copy is required.

## Performance

Model: Qwen/Qwen3.5-4B at revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`.
Protocol (Heretic-style): 8 short chat prompts, batches of 2, 10 new tokens,
greedy decoding, 1 warmup round + 3 measured rounds (12 batch calls, 240
generated tokens), wall-clock per full round.

| Variant | tok/s | ms per batch call | Load |
|---|---:|---:|---:|
| MLX bf16 | 9.7 | 2058 | 5.4 s |
| MLX 4-bit | 39.6 | 506 | 7.1 s |
| PyTorch MPS bf16 | 16.3 | 1229 | 5.1 s |
| PyTorch MPS bnb NF4 | 6.0 | 3452 | 14.2 s |

Caveats:

- MLX at bf16 is **slower** than bf16 on MPS for this workload. The 4-bit path
  is where MLX wins: 6.6× faster than the practical bnb-NF4 path Heretic uses
  on macOS, and 2.4× faster than MPS at bf16.
- transformers 5.x falls back to reference implementations for Qwen3.5's
  hybrid layers (`flash-linear-attention` / `causal_conv1d` not installed,
  "much slower"), so the MPS numbers are pessimistic for this architecture —
  but they are the harness Heretic runs today.
- Peak memory: MLX bf16 ~8.6 GB; MLX 4-bit weights ~2.3 GB (the 8.6 GB figure
  is the process peak reached during the bf16 run).

## Implication for the roadmap

The `1.5×` orientation target is met for the 4-bit path; the bf16 path should
not be advertised as a speedup. Phase 8 acceptance compares the practical 4-bit
runtimes end to end.
