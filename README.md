# ai-inference-bench

I am learning how AI models run on GPUs by checking whether simple hand calculations for memory and speed match what actually happens on the hardware.
I worked in automated software testing and timing measurement for nearly four years (Dec 2022 to Oct 2026). Now I am moving into AI inference performance work and using this repo to learn by running small tests myself.

## What I am trying to learn
1. Memory: If I calculate on paper how much GPU memory a model should use, how close is that to the real GPU reading?
2. Speed: How close is the real speed (tokens per second) to the simple limit from the GPU spec sheet?
3. Why guesses are off: When the real GPU runs slower or uses more memory than my guess, what caused it (memory bandwidth, GPU heat lowering the clock speed, or growing chat memory)?

## What is done so far
- Dec 24, 2026: Ran a baseline test on a Google Colab Tesla T4 GPU (float16, 300 runs each) using `day1_t4_s1_runner.ipynb`, with raw CSV logs saved in `results/s1_roofline_goodput/`.
  - Qwen2.5-1.5B-Instruct ran at 33.57 tokens/sec and used 2.92 GiB peak memory.
  - Qwen3-4B ran at 20.24 tokens/sec (compared to a simple 39.8 tokens/sec spec-sheet ceiling) and used 7.56 GiB peak memory. During the 300 runs, the T4 heated up to 82 C and dropped its clock speed from 1485 MHz to 1110 MHz, which was one reason real speed stayed below the spec-sheet estimate.
- Next: Write down my hand-calculated memory guesses for Qwen3-1.7B and Qwen3-4B first, then test them on a Colab L4 GPU and compare the guess with the real reading.

## Note on tools
I am still learning Python and PyTorch, so I use AI tools to help write parts of the runner scripts and charts. I run the tests myself, save the raw numbers, and keep only explanations I actually understand and can check from the data.
