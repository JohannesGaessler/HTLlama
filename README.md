# htllama

CLI tool for listing HTCondor GPUs and running interactive or `llama.cpp` workloads on HTCondor.

## Usage

### List available GPUs (default)

```bash
./htllama
```

Options:

- `--json` — output the GPU list as JSON
- `--all` — include unavailable/claimed GPUs
- `--pool <host>` — query a specific HTCondor collector

### Launch an interactive GPU shell

```bash
./htllama shell <gpu-name-substring>
```

Matches `<gpu-name-substring>` case-insensitively against GPU `DeviceName` and submits an interactive HTCondor job (`condor_submit -interactive`). By default it requests 1 GPU, 4 CPU cores, and RAM equal to the matched GPU's VRAM.

Options:

- `-c`, `--cpus <N>` — CPU cores to request (default: `4`)
- `-m`, `--memory`, `--ram <size>` — RAM to request, e.g. `16384`, `32G`, `32GiB` (default: matched GPU VRAM)
- `-g`, `--gpus <N>` — number of GPUs to request (default: `1`)
- `-s`, `--stack <name>` — execution stack/environment (`host`, `cuda11`, `cuda12`, `rocm72`; default: `host`)
- `--pool <host>` — query/submit to a specific HTCondor collector
- `--dry-run` — print the generated submit description without submitting

### Build `llama-bench` for a `llama.cpp` commit

```bash
./htllama build <commit>
```

Checks out `<commit>` (a commit SHA, branch, tag, or `pr<N>` for a GitHub PR) in the local `llama.cpp/` subdirectory (or a custom directory via `--dir`), transfers the source to HTCondor, and submits one build job per stack and GPU architecture, saving `llama-bench` to `~/.local/share/htllama/builds/<commit-hash>/<stack>-<arch>/llama-bench` and waiting for completion.

Options:

- `-s`, `--stack <name>` — target stack (`host`, `cuda11`, `cuda12`, `rocm72`; repeatable, default: `cuda12` for CUDA `cc < 7.5`, `rocm72` for ROCm, `host` otherwise)
- `-a`, `--arch <arch>` — GPU architecture to build, e.g. `cc89`, `cc120`, `gfx1151` (repeatable, default: auto-detected from GPUs in HTCondor)
- `--dir`, `--repo <path>` — local directory for the `llama.cpp` checkout (default: `./llama.cpp`)
- `--repo-url <url>` — git repository URL (default: `https://github.com/ggml-org/llama.cpp.git`)
- `-o`, `--output <dir>` — base output directory (default: `~/.local/share/htllama/builds`)
- `-c`, `--cpus <N>` — CPU cores to request per build job (default: `16`)
- `-m`, `--memory`, `--ram <size>` — RAM to request per build job (default: `16G`)
- `--ccache-dir <dir>` — `ccache` directory for host builds (default: `/local/shared/.cache/ccache`)
- `--cmake-args <args>` — additional CMake configure arguments
- `--pool <host>` — submit to a specific HTCondor collector
- `--no-wait`, `--detach` — submit jobs and exit without waiting
- `-f`, `--force`, `--rebuild` — rebuild even if a cached `llama-bench` binary already exists
- `--dry-run` — print generated submit descriptions and build scripts without submitting

### Run `llama-bench` across HTCondor GPUs

```bash
./htllama bench <commit>
```

Resolves `<commit>` to its full hash, builds any missing `llama-bench` binaries for the target stacks/GPUs, schedules one HTCondor GPU job per matching GPU model running `llama-bench -o json`, collects the JSON results into `~/.local/share/htllama/bench/<commit-hash>/`, and prints a summary table.

Options:

- `-m`, `--model <path>` — GGUF model path passed to `llama-bench` (repeatable; default: `/local/shared/llama_3-8b-q4_0.gguf`)
- `-s`, `--stack <name>` — target stack (`host`, `cuda11`, `cuda12`, `rocm72`; repeatable, default: `cuda12` for CUDA `cc < 7.5`, `rocm72` for ROCm, `host` otherwise)
- `-g`, `--gpu <substr>` — case-insensitive GPU `DeviceName` filter (repeatable; default: all GPU models)
- `-G`, `--exclude-gpu <substr>` — case-insensitive GPU `DeviceName` substring to exclude (repeatable)
- `-a`, `--arch <arch>` — GPU architecture filter/override (repeatable)
- `--gpus <N>` — GPUs to request per job (default: `1`)
- `-c`, `--cpus <N>` — CPU cores per job (default: `4`)
- `--memory`, `--ram <size>` — RAM per job (default: matched GPU VRAM)
- `-ngl`, `--n-gpu-layers <N>` — `-ngl` passed to `llama-bench`
- `-d`, `--depth`, `--n-depth <spec>` — context depth (`-d` passed to `llama-bench`; also `depth` in TOML)
- `-ub`, `--ubatch`, `--n-ubatch <spec>` — physical batch size (`-ub` passed to `llama-bench`; also `ubatch` in TOML)
- `-ctk`, `--cache-type-k <spec>`, `-ctv`, `--cache-type-v <spec>` — KV cache K/V types (`-ctk`/`-ctv` passed to `llama-bench`; also `cache-type-k`/`cache-type-v` in TOML)
- `--cache-types <k/v>` — explicit KV cache K/V type combinations (repeatable, or TOML `cache-types = ["f16/f16", "q8_0/q8_0", "q4_0/q4_0"]`)
- `--bench-args <args>` — additional `llama-bench` arguments
- `--gpu-clocks <spec>` — NVIDIA GPU graphics clock lock range in MHz (`<mhz>`, `<min>,<max>`, or TOML `[min, max]` passed to `nvidia-smi -lgc`; requires host hook)
- `--mem-clocks <spec>` — NVIDIA GPU memory clock lock range in MHz (`<mhz>`, `<min>,<max>`, or TOML `[min, max]` passed to `nvidia-smi -lmc`; requires host hook)
- `--sleep <seconds>` — seconds to sleep inside the job prior to running `llama-bench` (default: `0`)
- `--drop-reps <N>` — initial `llama-bench` repetitions to drop from evaluation (default: `0`)
- `--runs <N>` — number of benchmark runs (interleaved in `compare`, taking the median runtime before converting to t/s; default: `1`)
- `--samples` — show individual paired samples in the summary table instead of their median
- `-o`, `--output <dir>` — base output directory (default: `~/.local/share/htllama/bench`)
- `--md-out <file>` — write the Markdown summary table to `<file>` (default when using `--config`: `./out/<config>.md`)
- `--config <path>` — path to a TOML or JSON config file with `bench`/`compare` options (CLI flags override config values; supports `[benchmarks.<name>]` sections inheriting top-level defaults)
- `--pool <host>` — query/submit to a specific HTCondor collector
- `--no-wait`, `--detach` — submit jobs and exit without waiting
- `--cached-only` — only print the summary table from cached results without building or submitting jobs
- `--dry-run` — print generated submit descriptions and scripts without submitting

### Compare two commits

```bash
./htllama compare <new-commit> [<baseline-commit>]
```

Builds (if needed) and benchmarks `<new-commit>` against `<baseline-commit>` (or the `git merge-base` of `<new-commit>` with `master` when `<baseline-commit>` is omitted), then prints a side-by-side comparison table with percentage diffs. Accepts the same options as `htllama bench`.

### Benchmark full build times across machines

```bash
./htllama bench-build <commit>
```

Books each HTCondor machine exclusively (all cores and RAM), disables `ccache`, and benchmarks full non-native (`-DGGML_NATIVE=OFF`) builds for CPU-only as well as CUDA/ROCm backends available on that machine, reporting CPU model, cores, RAM, RAM frequency, wall time, and total CPU time.
