# AI Inference Bench

Before I run a model on a GPU, I write down what memory and speed I expect from simple math and the spec sheet. Then I run the test on Google Colab, save the output, and figure out why the real number missed.

I worked for nearly four years in automated software testing and timing validation at an engineering company (December 2022 – October 2026). I built this repo to learn AI inference performance from real measurements instead of just reading blog posts.

## Three questions I started with

1. How close is paper GPU memory math to what PyTorch actually uses?
2. How close is real token speed to the limit set by memory bandwidth?
3. When the GPU misses the guess, what caused it: Python overhead, heat or power limits, KV cache growth, or the kernel choice?

## All L4 estimates vs. real runs

Every test below ran on a Google Colab NVIDIA L4 (`300 GB/s` bandwidth, `72 W` power limit). L4 VRAM breakdown: `24.00 GiB` raw GDDR6 -> `22.49 GiB` (`23,034 MiB`) after ECC in `nvidia-smi` -> **`22.03 GiB`** (`22,563 MiB`) usable after the `-471 MiB` PyTorch CUDA context. Memory math is just weights plus KV cache. I committed the guess files in `predictions/` before each run.

| Test | My guess before running | Real measurement | How it went |
| :--- | :--- | :--- | :--- |
| Memory: Qwen3-1.7B, 1 user, 256 tokens | 3.23 GiB | 3.25 GiB | Hit (+0.02 GiB) |
| Memory: Qwen3-4B, 1 user, 256 tokens | 7.53 GiB | 7.61 GiB | Hit (+0.08 GiB) |
| Memory: Qwen3-1.7B, 32 users, 2048 tokens | 10.20 GiB | 13.49 GiB | Miss, too low |
| Memory: Qwen3-4B, 32 users, 2048 tokens | 16.49 GiB (tight, may OOM) | Out of memory | Hit |
| PyTorch: Qwen3-1.7B, 1 user, 256 tokens | 44 to 61 tok/s | 25.1 tok/s | Miss, too high |
| PyTorch: Qwen3-4B, 1 user, 256 tokens | 19 to 26 tok/s | 19.3 tok/s | Hit |
| PyTorch: Qwen3-4B, 1 user, 2048 tokens | 18 to 25 tok/s | 19.3 tok/s | Hit |
| vLLM FP16: Qwen3-1.7B, 1 user, 256 tokens | 57 to 70 tok/s | 67.9 tok/s | Hit |
| vLLM FP16: Qwen3-4B, 1 user, 256 tokens | 26 to 32 tok/s | 30.1 tok/s | Hit |
| vLLM FP16: Qwen3-4B, 32 users, 2048 tokens | Finishes, no OOM | Finished, 197.9 tok/s total | Hit |
| vLLM FP8: Qwen3-4B, 1 user, 256 tokens | 40 to 50 tok/s | 52.1 tok/s | Slightly over (+2.1 tok/s) |
| vLLM FP8: Qwen3-4B, 32 users, 2048 tokens | Faster than 197.9 (native FP8) | 200.4 tok/s total (+1.3%) | Right direction, wrong reason |
| vLLM AWQ: Qwen3-4B, 1 user, 256 tokens | 60 to 80 tok/s | 80.6 tok/s | Right at top edge (+0.6 tok/s) |
| vLLM AWQ: Qwen3-4B, 32 users, 2048 tokens | Faster than FP16 | 232.4 tok/s total (+17.5%) | Hit |

Out of 14 guesses, 9 landed cleanly in range or outcome, 2 landed just past the top edge, 2 missed clearly, and 1 was right by a hair for the wrong reason. The misses taught me more than the hits.

## Main takeaways

- **One-user memory math is reliable.** Weights plus KV cache stayed within 0.02 to 0.08 GiB of PyTorch on short single-user runs.
- **Batch prompt memory breaks simple math.** At 32 users and 2048 prompt tokens each, temporary buffers plus PyTorch's reserved memory pushed usage more than 4 GiB above weights + KV. Qwen3-4B crashed asking for a 1.19 GiB buffer with 1.17 GiB left.
- **Plain PyTorch wastes GPU bandwidth on small models.** Qwen3-1.7B only hit about 29% of the L4's 300 GB/s spec because the GPU kept waiting on Python to launch small steps. Switching to vLLM CUDA graphs jumped that to 77.9% (25.1 to 67.9 tok/s).
- **Serving engines fix OOM too.** With chunked prefill (`max_num_batched_tokens=8192`) and paged KV blocks, vLLM ran the exact 32-user Qwen3-4B case that crashed plain PyTorch.
- **Heat and power caps show up in timing.** The T4 dropped clock speed from 1485 to 1110 MHz (-25.3%) at 82 C. The L4 stayed near its 72 W limit and dipped from 1950 to 1860 MHz (-4.6%), creeping prompt wait time up slightly while single-user decode stayed flat.
- **Read the kernel log, not just the model name.** On `Qwen3-4B-FP8`, I expected native 8-bit math to pull well ahead at 32 users. It barely moved (+1.3% over FP16). The vLLM log showed `MarlinFp8LinearKernel` (`W8A16`) ran activations unquantized, so heavy prompt math still ran in 16-bit while the 32-user KV cache stayed in 16-bit too. Meanwhile, 4-bit AWQ won both 1-user speed (80.6 tok/s) and 32-user throughput (232.4 tok/s).

## Charts

Generated from the measured L4 numbers using [charts/make_charts.py](charts/make_charts.py).

![L4 memory hand math vs real GPU](charts/l4_memory_handmath_vs_gpu.png)

![L4 single-user speed progression](charts/l4_speed_progression.png)

![L4 32-user throughput and VRAM breakdown](charts/l4_batch32_quantization.png)

## Tests in order

### 1. T4 baseline in PyTorch (December 24, 2026)

300 runs per model, float16, 128-token prompt.

| Model | Speed | Share of 320 GB/s spec | Peak memory | Max temp |
| :--- | :---: | :---: | :---: | :---: |
| Qwen2.5-1.5B-Instruct | 33.57 tok/s | 32.4% | 2.92 GiB | 81 C |
| Qwen3-4B | 20.24 tok/s | 50.9% | 7.56 GiB | 82 C |

On paper, Qwen3-4B's speed ceiling on a 320 GB/s T4 is 39.8 tok/s. Heat pushed the T4 to 82 C and 70.6 W, dropping its clock 25.3% (1485 down to 1110 MHz).

Notebook: [day1_t4_s1_runner.ipynb](day1_t4_s1_runner.ipynb) | Logs: [results/s1_roofline_goodput/](results/s1_roofline_goodput/)

### 2. L4 memory in PyTorch (December 27, 2026)

Float16, `22.03 GiB` usable VRAM (`24.00 GiB` raw GDDR6 -> `22.49 GiB` / `23,034 MiB` after ECC -> `22.03 GiB` / `22,563 MiB` after `-471 MiB` CUDA context). `Qwen3-4B` uses explicit `head_dim=128` (`36` layers, `8` KV heads -> `144.0 KiB/tok` FP16 KV cache); `Qwen3-1.7B` uses `112.0 KiB/tok`.

| Model | Users x prompt | Weights + KV guess | Peak used | PyTorch reserved | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Qwen3-1.7B | 1 x 256 | 3.23 GiB | 3.25 GiB | 3.27 GiB | Fit (+0.02 GiB) |
| Qwen3-1.7B | 32 x 2048 | 10.20 GiB | 13.49 GiB | 14.78 GiB | Fit (+3.29 GiB) |
| Qwen3-4B | 1 x 256 | 7.53 GiB | 7.61 GiB | 7.63 GiB | Fit (+0.08 GiB) |
| Qwen3-4B | 32 x 2048 | 16.49 GiB | 17.87 GiB | 20.63 GiB | Out of memory |

**Bug I caught:** On my first combined run (`l4_4tests_results.csv`), Qwen3-4B loaded at 14.59 GiB instead of 7.55 GiB. A leftover reference in the loop held Qwen3-1.7B's ~7.1 GiB KV cache in VRAM. Wrapping each test inside its own function dropped Qwen3-4B back to 7.55 GiB (`l4_4b_clean_results.csv`).

Notebook: [s1_l4_memory_4tests.ipynb](s1_l4_memory_4tests.ipynb) | Helper: [config_audit.py](config_audit.py) | Guesses: [predictions/memory_guess_l4.md](predictions/memory_guess_l4.md) | CSVs: [l4_4tests_results.csv](results/l4/l4_4tests_results.csv), [l4_4b_clean_results.csv](results/l4/l4_4b_clean_results.csv)

### 3. L4 speed in PyTorch (December 27, 2026)

Float16, 1 user, 128 new tokens, median of 5 runs after 2 warmups.

| Model | Prompt | TTFT (median) | Decode speed | Share of 300 GB/s spec | Temp / Power / Clock |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Qwen3-1.7B | 256 | 46.1 ms | 25.1 tok/s (39.9 ms/tok) | ~29% | 51-57 C / ~53 W / 2040 MHz |
| Qwen3-4B | 256 | 61.1 ms | 19.3 tok/s (51.8 ms/tok) | ~52% | 62-69 C / ~70-72 W / 2025-2040 MHz |
| Qwen3-4B | 2048 | 400.3 ms | 19.3 tok/s (51.8 ms/tok) | ~54% | 70-77 C / ~72 W / 1950 -> 1860 MHz |

An 8x longer prompt made TTFT jump 6.55x (61.1 to 400.3 ms), while decode speed stayed flat at 19.3 tok/s. As the clock dipped 4.6% at the 72 W cap during the 2048-token runs, TTFT crept from 395.8 to 404.3 ms (+2.1%). Decode did not budge. On Qwen3-4B, the L4 (19.3 tok/s, 300 GB/s) ran ~4.6% slower than the T4 (20.24 tok/s, 320 GB/s), close to its 6.25% narrower bandwidth spec.

Notebook: [s2_l4_speed_3tests.ipynb](s2_l4_speed_3tests.ipynb) | Guesses: [predictions/speed_guess_l4.md](predictions/speed_guess_l4.md) | CSV: [l4_speed_results.csv](results/l4/l4_speed_results.csv)

### 4. L4 speed in vLLM 0.36.0 — PyTorch vs. vLLM (December 28, 2026)

Float16 via `vllm bench latency`. Settings: `max_model_len=4096`, `gpu_memory_utilization=0.90`, `enable_prefix_caching=False`, FlashAttention 2, CUDA graphs on, chunked prefill (`max_num_batched_tokens=8192`). Batch 1 used 2 warmups and 5 timed runs; batch 32 used 1 warmup and 2 timed runs.

| Model | Users x prompt | Plain PyTorch (L4) | vLLM 0.36.0 (L4) | Difference |
| :--- | :---: | :---: | :---: | :--- |
| Qwen3-1.7B | 1 x 256 | 25.1 tok/s (~5.11 s total) | 67.9 tok/s (1.89 s avg) | 2.71x faster (~233.6 GB/s, 77.9% of spec) |
| Qwen3-4B | 1 x 256 | 19.3 tok/s (~6.64 s total) | 30.1 tok/s (4.26 s avg) | 1.56x faster (~241.9 GB/s, 80.6% of spec) |
| Qwen3-4B | 32 x 2048 | Out of memory | 197.9 tok/s total, 6.2/user (20.70 s avg) | Survived without OOM |

The PyTorch totals (5.11 s and 6.64 s) are TTFT plus 127 decode steps. Turning on CUDA graphs cut the Python wait between steps. Chunked prefill kept peak temporary activations at 0.58 GiB instead of crashing on one giant buffer, and paged KV cache packed 1200 blocks (76,800 tokens, 10.55 GiB) into the leftover VRAM. All 32 users peaked at 88.1% KV usage.

Notebook: [s3_l4_vllm_3tests.ipynb](s3_l4_vllm_3tests.ipynb) | Guesses: [predictions/vllm_guess_l4.md](predictions/vllm_guess_l4.md) | CSV: [l4_vllm_results.csv](results/l4/l4_vllm_results.csv)

### 5. L4 quantization in vLLM 0.36.0 — FP16 vs. FP8 vs. 4-bit AWQ (December 28, 2026)

Same Qwen3-4B model family and vLLM settings (`max_model_len=4096`, `gpu_memory_utilization=0.90`, `enable_prefix_caching=False`). I ran `Qwen/Qwen3-4B-FP8` with `--dtype auto` and `Qwen/Qwen3-4B-AWQ` with `--dtype float16`.

| Format | Weights in VRAM | KV cache pool | 32-user KV peak | 1 user (256 -> 128) | 32 users (2048 -> 128) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| FP16 | 7.56 GiB | 10.55 GiB (76,800 tok) | 88.1% | 30.1 tok/s (4.26 s) | 197.9 tok/s, 6.2/user (20.70 s) |
| FP8 (8-bit) | 4.23 GiB | 13.78 GiB (100,352 tok) | 67.4% | 52.1 tok/s (2.46 s, 1.73x) | 200.4 tok/s, 6.3/user (20.44 s, +1.3%) |
| AWQ (4-bit) | 2.50 GiB | 15.40 GiB (112,128 tok) | 62.1% | 80.6 tok/s (1.59 s, 2.68x) | 232.4 tok/s, 7.3/user (17.62 s, +17.5%) |

For 1 user, weight size ran the show: FP8 dropped weights by ~44% and sped up decode 1.73x; 4-bit AWQ dropped weights by ~67% and hit 80.6 tok/s (4.18x faster than Phase 2 plain PyTorch on the same L4). Neither hit a full 2x or 4x jump because `embed_tokens` and `lm_head` stay in 16-bit (~0.78 GB) in both checkpoints.

At 32 users, I got surprised. The L4 supports FP8 natively, so I expected FP8 to pull well ahead of FP16. Instead it gained 1.3% (200.4 vs. 197.9 tok/s). The startup log explained why: `MarlinFp8LinearKernel runs ... activations as unquantized`. Because this checkpoint uses block-128 FP8 scales, vLLM stored weights in 8-bit to save bandwidth (`W8A16`) and ran the math unquantized in bfloat16. On heavy 32-user prefill — with the 32-user KV cache also staying in 16-bit (~9.3 GiB read per decode step) — that left FP8 close to FP16. 4-bit AWQ (`MarlinLinearKernel`) moved even fewer bytes and finished 3.08 s faster than FP16.

Shrinking weights also opened real room for chat memory: +3.23 GiB (+30.7% more token slots) with FP8 and +4.85 GiB (+46.0% more token slots) with 4-bit AWQ.

Notebook: [s4_l4_quant_4tests.ipynb](s4_l4_quant_4tests.ipynb) | Guesses: [predictions/quant_guess_l4.md](predictions/quant_guess_l4.md) | CSV: [l4_vllm_quant_results.csv](results/l4/l4_vllm_quant_results.csv)

## How to run

Open any notebook in Google Colab, pick the GPU named in the file (`T4` or `L4`), and run the cells. Keep two things in mind: `s1_l4_memory_4tests.ipynb` holds both the buggy first combined cell and the clean isolated Qwen3-4B cell, and the L4 notebooks end with `runtime.unassign()` so the GPU disconnects right after saving results.

## Limits

- The T4 run averaged 300 iterations per model. The L4 speed tests used 5 timed runs for batch 1 and 2 timed runs for batch 32.
- Comparing `1 x 256` against `32 x 2048` changed batch size and prompt length at the same time; separating those two effects requires a controlled `2x2` sweep (`Batch {1, 32} x Prompt {256, 2048}`).
- All summary CSVs are in `results/`. The raw per-command `vllm_*.json` files stayed in Colab temporary storage, so the full printed logs live inside `s3_l4_vllm_3tests.ipynb` and `s4_l4_quant_4tests.ipynb`.
- Phase 4 measured speed and memory only. I have not tested answer quality (accuracy or evals) across FP16, FP8, and 4-bit AWQ yet.
- No server-level arrival-rate tests (Poisson/QPS) yet; `vllm bench latency` measures fixed batch completion time.

## Next

Building `serving_v2/` inside this repo: a Two-Layer GPU Roofline, Multilingual Serving Cost, Hybrid Routing, and CI-Gated Goodput Engine on `Qwen3-4B` (`FP16` vs. `4-bit AWQ`).
Next runs add a controlled `2x2` batch/prompt sweep, steady and bursty online serving (`vllm bench serve`) across EN/HI/TA prompts, Prometheus/Grafana V1 metrics, and a joint accuracy-and-latency `pytest` CI gate.

## Note on tools

I am still learning Python and PyTorch, so AI tools helped me draft parts of the runner scripts and chart code. I ran every GPU test myself, saved the outputs, and kept only explanations I can verify directly from the logs.
