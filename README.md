"AI inference bench" 

I am learning how AI models run on GPUs and checking if my simple guesses for memory and speed match what really happens on the hardware.

I worked in automated software testing and timing measurement for nearly four years (Dec 2022 to Oct 2026). Now I am moving into AI inference performance work and using this repo to learn by running small tests myself.

"What I am trying to learn here?"
1. Memory: If I calculate how much GPU memory a model needs on paper, how close is that to the real GPU reading?
2. Speed: How close is the real speed (tokens per second) to the speed written on the GPU spec sheet?
3. Why guesses are off: When the real GPU runs slower or uses more memory than my guess, what caused it (real memory speed, GPU heat slowing the chip down, or growing chat memory)?

"What is done so far?"
- Dec 24, 2026: Ran a first baseline test on a Google Colab Tesla T4 GPU using Qwen2.5-1.5B-Instruct and Qwen3-4B (float16, 300 runs each). The notebook is saved here as `day1_t4_s1_runner.ipynb`. On Qwen3-4B, the T4 heated up to 82 C and dropped its clock speed from 1485 MHz to 1110 MHz, which pulled speed below the spec-sheet estimate.
- Next: Write down my memory guesses for Qwen3-1.7B and Qwen3-4B first, then test them on a Colab L4 GPU and compare the guess with the real number.

Note on tools : I am still learning Python and PyTorch, so I use AI tools to help write parts of the runner scripts and charts. I run the tests myself, save the raw numbers, and keep only explanations I actually understand and can check from the data.
