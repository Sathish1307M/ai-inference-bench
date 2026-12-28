# L4 GPU vLLM guesses (before running the test)

Date: Dec 28, 2026
GPU: Google Colab NVIDIA L4 (22.03 GiB usable, 300 GB/s bandwidth, 72 W limit)
Engine: vLLM (float16, using built-in `vllm bench latency`)

In Phases 1 and 2, plain PyTorch hit two walls on this same L4:
1. Qwen3-1.7B (1 user) got stuck at 25.1 tok/s (~5.1 s for 128 tokens) because the GPU was waiting on Python.
2. Qwen3-4B (32 users x 2048 tokens) crashed with CUDA OOM.

I am saving these guesses before running vLLM on the exact same 3 tests.

| Model | Users | Prompt tokens | Plain PyTorch on L4 | My vLLM guess | Real vLLM result (TBD) |
| :--- | :---: | :---: | :--- | :--- | :--- |
| Qwen3-1.7B | 1 | 256 | 25.1 tok/s (~5.1 s) | 57 to 70 tok/s (~1.8 to 2.2 s) | TBD |
| Qwen3-4B | 1 | 256 | 19.3 tok/s (~6.6 s) | 26 to 32 tok/s (~4.0 to 4.9 s) | TBD |
| Qwen3-4B | 32 | 2048 | OOM crash | Finishes with zero OOM | TBD |
