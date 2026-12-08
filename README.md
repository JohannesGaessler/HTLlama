# htllama

CLI tool for listing HTCondor GPUs and running `llama.cpp` workloads on HTCondor.

## Usage

By default, running `htllama` lists all GPUs currently available in HTCondor:

```bash
./htllama
```

Options:

- `--json` — output the GPU list as JSON
- `--all` — include unavailable/claimed GPUs
- `--pool <host>` — query a specific HTCondor collector
