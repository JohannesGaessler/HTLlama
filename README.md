# HTLlama

Automated benchmarking of `llama.cpp` commits on HTCondor GPU clusters using `llama-bench`.

## Features

- Checks out any `llama.cpp` commit, tag, or branch in a dedicated workspace (`workspaces/llama.cpp`) using `~/Projects/llama.cpp` as a local git reference if available.
- Compiles `llama-bench` per backend (`cuda` in `/opt/cuda`, `cuda11` in `/opt/cuda-11.7` for older NVIDIA GPUs, `rocm` in `/opt/rocm` for AMD GPUs) and caches binaries under `builds/<short_sha>/<backend>/`.
- Generates per-job wrapper scripts and an HTCondor submit file (`bench.sub`), targeting `/opt/condor` and assuming GGUF models exist in `/opt/models` on all execution nodes.
- Supports filtering GPUs via HTCondor `require_gpus` (e.g. `--gpu "RTX 4090"`), running across multiple models/GPUs, waiting for completion (`--wait`), and summarizing JSON results.

## Usage

Run directly via `./bin/htllama` or `python3 -m htllama` (or install with `pip install -e .`):

```bash
# List available GGUF models in /opt/models
./bin/htllama models

# Checkout, compile for CUDA, submit HTCondor jobs, and wait for results
./bin/htllama run b12680 -m Qwen3.5-0.8B-Q8_0.gguf --gpu "RTX 4090" --wait

# Benchmark on AMD (ROCm) and old NVIDIA (CUDA 11) GPUs
./bin/htllama run b12680 -B rocm -B cuda11 -m qwen_3-1b-q4_0.gguf --wait

# Or run across all configured backends (cuda, cuda11, rocm)
./bin/htllama run b12680 -B all -m qwen_3-1b-q4_0.gguf --wait

# Compare two commits using llama.cpp's scripts/compare-llama-bench.py
./bin/htllama compare b12679 b12680 -m Qwen3.5-0.8B-Q8_0.gguf --gpu "RTX 4090"
# Or via `run` with two commits:
./bin/htllama run b12679 b12680 -m Qwen3.5-0.8B-Q8_0.gguf --gpu "RTX 4090" --wait

# Benchmark across multiple models and GPUs
./bin/htllama run 12d47ba2f -m Qwen3.5-0.8B-Q8_0.gguf -m qwen_3.5-9b-q8_0.gguf --gpu "RTX 4090" --gpu "RTX 5090"

# Build only
./bin/htllama build b12680

# Check HTCondor queue
./bin/htllama status

# Summarize results from a previous run
./bin/htllama results <run_dir>
```

## Configuration

Defaults are configured in [htllama.toml](htllama.toml).
