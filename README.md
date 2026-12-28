# ai-inference-bench

I am learning how AI models run on GPUs by checking whether simple hand calculations for memory and speed match what actually happens on the hardware. I worked in automated software testing and timing measurement for nearly four years (Dec 2022 to Oct 2026). Now I am moving into AI inference performance work and using this repo to learn by running small tests myself.

## What I am trying to learn

1. Memory: If I calculate on paper how much GPU memory a model should use, how close is that to the real GPU reading?
2. Speed: How close is the real speed (tokens per second) to the simple limit from the GPU spec sheet?
3. Why guesses are off: When the real GPU runs slower or uses more memory than my guess, what caused it (memory bandwidth, GPU heat lowering the clock speed, or growing chat memory)?

## What is done so far

- Dec 24, 2026: Ran a baseline test on a Google Colab Tesla T4 GPU (float16, 300 runs each) using `day1_t4_s1_runner.ipynb`, with raw CSV logs saved in `results/s1_roofline_goodput/`.
  - Qwen2.5-1.5B-Instruct ran at 33.57 tokens/sec and used 2.92 GiB peak memory.
  - Qwen3-4B ran at 20.24 tokens/sec (compared to a simple 39.8 tokens/sec spec-sheet ceiling) and used 7.56 GiB peak memory. During the 300 runs, the T4 heated up to 82 C and dropped its clock speed from 1485 MHz to 1110 MHz, which was one reason real speed stayed below the spec-sheet estimate.
- Dec 27-28, 2026: Ran memory, plain PyTorch speed, and vLLM v0.36.0 benchmarks on a Google Colab NVIDIA L4 GPU (`s1_l4_memory_4tests.ipynb`, `s2_l4_speed_3tests.ipynb`, `s3_l4_vllm_3tests.ipynb`), writing down pre-run guesses in `predictions/` before each test.
- Next (Phase 4): Compare quantization on the same Colab L4 in vLLM (`Qwen3-4B` in `FP16` vs. `FP8` vs. `4-bit AWQ`) for both 1 user and 32 users.

## Note on tools

I am still learning Python and PyTorch, so I use AI tools to help write parts of the runner scripts and charts. I run the tests myself, save the raw numbers, and keep only explanations I actually understand and can check from the data.

## Results so far

### 1. Tesla T4 baseline (Dec 24, 2026 — PyTorch, float16, prompt 128)

- `Qwen2.5-1.5B-Instruct`: 33.57 tok/s (2.92 GiB, 32.4% of 320 GB/s spec), max 81 C.
- `Qwen3-4B`: 20.24 tok/s (7.56 GiB, 50.9% of 320 GB/s spec). Hit 82 C / 70.6 W and dropped clock from 1485 MHz to 1110 MHz (-25.3%).

### 2. Colab L4 memory test — hand math vs. real GPU (Dec 27, 2026 — float16, 22.03 GiB usable)

Full notes and debugging story are in [predictions/memory_guess_l4.md](predictions/memory_guess_l4.md).

| Model | Batch x Prompt | Weights + KV guess | Measured peak used | PyTorch reserved | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Qwen3-1.7B | 1 x 256 | 3.23 GiB | 3.25 GiB | 3.27 GiB | Fit (+0.02 GiB) |
| Qwen3-1.7B | 32 x 2048 | 10.20 GiB | 13.49 GiB | 14.78 GiB | Fit (+3.29 GiB) |
| Qwen3-4B | 1 x 256 | 7.53 GiB | 7.61 GiB | 7.63 GiB | Fit (+0.08 GiB) |
| Qwen3-4B | 32 x 2048 | 16.49 GiB | 17.87 GiB | 20.63 GiB | OOM (needed 1.19 GiB buffer, 1.17 GiB free) |

What I learned:
- For 1 user with a short prompt, weights + KV math matched PyTorch within 0.02 to 0.08 GiB.
- For 32 long prompts, temporary working memory jumped past my rough 1.5 GiB guess (+3.29 GiB on 1.7B), and PyTorch kept another 1.29 to 2.76 GiB aside in reserved memory.
- Debugging catch: on my first combined run, a leftover reference to Qwen3-1.7B's ~7.1 GiB KV cache kept Qwen3-4B loading at 14.59 GiB instead of 7.55 GiB. Isolating each test inside a function fixed it.

### 3. Colab L4 speed — PyTorch vs. vLLM v0.36.0 (Dec 27-28, 2026 — float16)

Pre-run guesses and full logs are in [predictions/speed_guess_l4.md](predictions/speed_guess_l4.md) and [predictions/vllm_guess_l4.md](predictions/vllm_guess_l4.md).

PyTorch `Qwen3-4B` (5 runs, gen 128):
- Prompt 256: 61.1 ms median TTFT (60.7-61.5), 51.8 ms/tok decode (19.3 tok/s, 51.8% of 300 GB/s spec), 62 -> 69 C, 2040 -> 2025 MHz.
- Prompt 2048: 400.3 ms median TTFT (395.8-404.3), 51.8 ms/tok decode (19.3 tok/s), 70 -> 77 C, 1950 -> 1860 MHz.
- Making the prompt 8x longer slowed first-word wait by 6.55x while decode speed stayed flat. As clock dipped 1950 -> 1860 MHz (-4.6%) at the 72 W power limit, TTFT crept up 395.8 -> 404.3 ms (+2.1%), while decode stayed flat — prefill tracks compute clock, single-user decode tracks memory bandwidth.
- Compared to T4 (20.24 tok/s, 320 GB/s spec), L4 (19.3 tok/s, 300 GB/s spec) typed ~4.6% slower on Qwen3-4B — close to L4's 6.25% narrower memory spec. Both cards hit ~51-52% of spec in plain PyTorch.

Switching the exact same L4 to `vllm bench latency` (v0.36.0, FlashAttention 2, CUDA graphs, `max_model_len=4096`, `gpu_memory_utilization=0.90`, `enable_prefix_caching=False`):

| Test (input -> output) | Plain PyTorch (L4) | vLLM v0.36.0 (L4) | Difference |
| :--- | :---: | :---: | :--- |
| Qwen3-1.7B, 1 user (256 -> 128) | 25.1 tok/s (~5.11 s total) | 67.9 tok/s (1.89 s avg) | 2.71x faster (233.6 GB/s, 77.9% of spec) |
| Qwen3-4B, 1 user (256 -> 128) | 19.3 tok/s (~6.64 s total) | 30.1 tok/s (4.26 s avg) | 1.56x faster (241.9 GB/s, 80.6% of spec) |
| Qwen3-4B, 32 users (2048 -> 128) | OOM crash | Survived (20.70 s avg) | 197.9 total tok/s (6.2 tok/s per user) |

Why it improved:
- CUDA graphs removed most of the Python launch wait between steps, pushing memory bandwidth use from ~28.8% to ~77.9% on Qwen3-1.7B and from ~51.8% to ~80.6% on Qwen3-4B (larger relative gain on the smaller 1.7B model).
- Chunked prefill (`max_num_batched_tokens=8192`) kept peak temporary activations at 0.58 GiB instead of crashing on a single large buffer, and paged KV cache (1200 blocks / 76,800 tokens = 10.55 GiB) ran the 32-user batch cleanly at 88.1% KV usage.

Note: raw `l4_speed_results.csv` and `vllm_*.json` outputs came from Colab temporary `/content/` storage; full executed notebook logs are saved in `s2_l4_speed_3tests.ipynb` and `s3_l4_vllm_3tests.ipynb`.
