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
- `-s`, `--stack <name>` — execution stack/environment (`host`, `cuda11`, `cuda12`; default: `host`)
- `--pool <host>` — query/submit to a specific HTCondor collector
- `--dry-run` — print the generated submit description without submitting

### Build `llama-bench` for a `llama.cpp` commit

```bash
./htllama build <commit>
```

Checks out `<commit>` of `llama.cpp` (in the HTCondor scratch directory by default, or in a custom directory via `--dir`) and submits one HTCondor build job per stack and GPU architecture, saving `llama-bench` to `~/.local/share/htllama/builds/<commit-hash>/<stack>-<arch>/llama-bench` and waiting for completion.

Options:

- `-s`, `--stack <name>` — target stack (`host`, `cuda11`, `cuda12`; repeatable, default: `host`)
- `-a`, `--arch <arch>` — GPU architecture to build, e.g. `cc89`, `cc120`, `gfx1151` (repeatable, default: auto-detected from GPUs in HTCondor)
- `--dir`, `--repo <path>` — custom local directory for the `llama.cpp` checkout (default: clone in HTCondor scratch)
- `--repo-url <url>` — git repository URL (default: `https://github.com/ggml-org/llama.cpp.git`)
- `-o`, `--output <dir>` — base output directory (default: `~/.local/share/htllama/builds`)
- `-c`, `--cpus <N>` — CPU cores to request per build job (default: `16`)
- `-m`, `--memory`, `--ram <size>` — RAM to request per build job (default: `16G`)
- `--ccache-dir <dir>` — `ccache` directory for host builds (default: `/local/shared/.cache/ccache`)
- `--cmake-args <args>` — additional CMake configure arguments
- `--pool <host>` — submit to a specific HTCondor collector
- `--no-wait`, `--detach` — submit jobs and exit without waiting
- `--dry-run` — print generated submit descriptions and build scripts without submitting

### Run `llama-bench` across HTCondor GPUs

```bash
./htllama bench <commit>
```

Resolves `<commit>` to its full hash, builds any missing `llama-bench` binaries for the target stacks/GPUs, schedules one HTCondor GPU job per matching GPU model running `llama-bench -o json`, collects the JSON results into `~/.local/share/htllama/bench/<commit-hash>/`, and prints a summary table.

Options:

- `-m`, `--model <path>` — GGUF model path passed to `llama-bench` (repeatable; default: `/local/shared/llama_3-8b-q4_0.gguf`)
- `-s`, `--stack <name>` — target stack (`host`, `cuda11`, `cuda12`; repeatable, default: `host`)
- `-g`, `--gpu <substr>` — case-insensitive GPU `DeviceName` filter (repeatable; default: all GPU models)
- `-a`, `--arch <arch>` — GPU architecture filter/override (repeatable)
- `--gpus <N>` — GPUs to request per job (default: `1`)
- `-c`, `--cpus <N>` — CPU cores per job (default: `4`)
- `--memory`, `--ram <size>` — RAM per job (default: matched GPU VRAM)
- `-ngl`, `--n-gpu-layers <N>` — `-ngl` passed to `llama-bench`
- `--bench-args <args>` — additional `llama-bench` arguments
- `-o`, `--output <dir>` — base output directory (default: `~/.local/share/htllama/bench`)
- `--pool <host>` — query/submit to a specific HTCondor collector
- `--no-wait`, `--detach` — submit jobs and exit without waiting
- `--dry-run` — print generated submit descriptions and scripts without submitting
