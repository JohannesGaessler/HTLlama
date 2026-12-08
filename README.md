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
