from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

from htllama.config import BenchConfig, CondorConfig
from htllama.git_build import CommitInfo


@dataclass
class BenchJobSpec:
    job_index: int
    model_path: str
    model_name: str
    gpu_filter: str | None
    bench_args: list[str]
    wrapper_script: str
    result_file: str


def condor_env(condor_dir: str) -> dict[str, str]:
    env = os.environ.copy()
    env["CONDOR_CONFIG"] = f"{condor_dir}/etc/condor_config"
    env["PATH"] = f"{condor_dir}/bin:{condor_dir}/sbin:{env.get('PATH', '')}"
    py_path = f"{condor_dir}/lib/python3"
    if env.get("PYTHONPATH"):
        env["PYTHONPATH"] = f"{py_path}:{env['PYTHONPATH']}"
    else:
        env["PYTHONPATH"] = py_path
    return env


def _sanitize_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def resolve_model_path(model: str, models_dir: str) -> Path:
    p = Path(model)
    if p.is_absolute():
        return p
    return Path(models_dir) / model


def create_run_dir(runs_dir: Path, short_sha: str) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = runs_dir / f"{ts}_{short_sha}"
    (run_dir / "jobs").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "results").mkdir(parents=True, exist_ok=True)
    return run_dir


def build_bench_args(bench_cfg: BenchConfig, extra_args: list[str] | None = None) -> list[str]:
    args = [
        "-r",
        str(bench_cfg.repetitions),
        "-p",
        str(bench_cfg.n_prompt),
        "-n",
        str(bench_cfg.n_gen),
        "-ngl",
        str(bench_cfg.n_gpu_layers),
    ]
    args.extend(bench_cfg.extra_args)
    if extra_args:
        args.extend(extra_args)
    return args


def _format_require_gpus(gpu_filter: str) -> str:
    if any(op in gpu_filter for op in ("==", "!=", ">=", "<=", ">", "<", "regexp", "&&", "||")):
        return gpu_filter
    escaped = gpu_filter.replace('"', '\\"')
    return f'regexp("{escaped}", DeviceName)'


def submit_benchmark_jobs(
    run_dir: Path,
    llama_bench_bin: Path,
    commit_info: CommitInfo,
    models: list[str],
    condor_cfg: CondorConfig,
    bench_cfg: BenchConfig,
    gpu_filters: list[str] | None = None,
    extra_bench_args: list[str] | None = None,
    check_models: bool = True,
    dry_run: bool = False,
) -> tuple[int | None, Path]:
    filters = gpu_filters if gpu_filters else ([condor_cfg.gpu_filter] if condor_cfg.gpu_filter else [None])
    base_bench_args = build_bench_args(bench_cfg, extra_bench_args)

    job_specs: list[BenchJobSpec] = []
    idx = 0
    for model in models:
        model_path = resolve_model_path(model, bench_cfg.models_dir)
        if check_models and not model_path.exists():
            raise FileNotFoundError(
                f"Model not found locally: {model_path} (pass --no-check-model if it only exists on execution nodes)"
            )
        for gpu_filter in filters:
            safe_model = _sanitize_name(model_path.stem)
            safe_gpu = _sanitize_name(gpu_filter) if gpu_filter else "anygpu"
            result_file = f"bench_{idx:02d}_{safe_model}_{safe_gpu}.json"
            wrapper_rel = f"jobs/run_{idx:02d}.sh"
            wrapper_abs = run_dir / wrapper_rel

            cmd_str = " ".join(
                shlex.quote(x)
                for x in ["./llama-bench", "-m", str(model_path), "-o", "json", *base_bench_args]
            )
            script_content = "\n".join(
                [
                    "#!/usr/bin/env bash",
                    "set -euo pipefail",
                    'echo "=== HTLlama Benchmark Job ==="',
                    'echo "Host: $(hostname)"',
                    'echo "Date: $(date -Iseconds)"',
                    f'echo "Commit: {commit_info.full_sha}"',
                    f'echo "Model: {model_path}"',
                    'echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"',
                    "if command -v nvidia-smi >/dev/null 2>&1; then",
                    "  nvidia-smi -L || true",
                    "fi",
                    "chmod +x ./llama-bench",
                    f"{cmd_str} > {shlex.quote(result_file)}",
                    f'echo "Benchmark finished: {result_file}"',
                    "",
                ]
            )
            wrapper_abs.write_text(script_content)
            wrapper_abs.chmod(0o755)

            job_specs.append(
                BenchJobSpec(
                    job_index=idx,
                    model_path=str(model_path),
                    model_name=model_path.name,
                    gpu_filter=gpu_filter,
                    bench_args=base_bench_args,
                    wrapper_script=wrapper_rel,
                    result_file=result_file,
                )
            )
            idx += 1

    submit_lines = [
        "universe = vanilla",
        f"transfer_input_files = {llama_bench_bin}",
        "should_transfer_files = YES",
        "when_to_transfer_output = ON_EXIT",
        f"request_cpus = {condor_cfg.request_cpus}",
        f"request_memory = {condor_cfg.request_memory}",
        f"request_disk = {condor_cfg.request_disk}",
        f"request_gpus = {condor_cfg.request_gpus}",
        "output = logs/job_$(Cluster)_$(Process).out",
        "error = logs/job_$(Cluster)_$(Process).err",
        "log = logs/condor_$(Cluster).log",
        f'+HTLlamaCommit = "{commit_info.full_sha}"',
    ]
    for line in condor_cfg.extra_submit_lines:
        submit_lines.append(line)

    submit_lines.append("")
    for spec in job_specs:
        submit_lines.append(f"executable = {spec.wrapper_script}")
        submit_lines.append(f"transfer_output_files = {spec.result_file}")
        submit_lines.append(
            f'transfer_output_remaps = "{spec.result_file} = results/{spec.result_file}"'
        )
        if spec.gpu_filter:
            submit_lines.append(f"require_gpus = {_format_require_gpus(spec.gpu_filter)}")
        else:
            submit_lines.append("require_gpus = true")
        submit_lines.append("queue 1")
        submit_lines.append("")

    submit_file = run_dir / "bench.sub"
    submit_file.write_text("\n".join(submit_lines))

    cluster_id: int | None = None
    if not dry_run:
        env = condor_env(condor_cfg.condor_dir)
        res = subprocess.run(
            ["condor_submit", str(submit_file)],
            cwd=run_dir,
            env=env,
            text=True,
            capture_output=True,
        )
        print(res.stdout, end="")
        if res.stderr:
            print(res.stderr, end="")
        if res.returncode != 0:
            raise RuntimeError(f"condor_submit failed with exit code {res.returncode}")

        match = re.search(r"submitted to cluster (\d+)", res.stdout)
        if match:
            cluster_id = int(match.group(1))

    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "commit": asdict(commit_info),
        "llama_bench_bin": str(llama_bench_bin),
        "cluster_id": cluster_id,
        "submit_file": str(submit_file),
        "jobs": [asdict(j) for j in job_specs],
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return cluster_id, submit_file


def wait_for_cluster(condor_dir: str, run_dir: Path, cluster_id: int) -> int:
    log_file = run_dir / "logs" / f"condor_{cluster_id}.log"
    env = condor_env(condor_dir)
    res = subprocess.run(
        ["condor_wait", str(log_file)],
        cwd=run_dir,
        env=env,
        text=True,
    )
    return res.returncode


def print_status(condor_dir: str, cluster_id: int | None = None) -> int:
    env = condor_env(condor_dir)
    cmd = ["condor_q"]
    if cluster_id is not None:
        cmd.append(str(cluster_id))
    res = subprocess.run(cmd, env=env, text=True)
    return res.returncode


def summarize_results(run_dir: Path) -> None:
    results_dir = run_dir / "results"
    files = sorted(results_dir.glob("*.json"))
    if not files:
        print(f"No JSON result files found in {results_dir}")
        return

    rows: list[tuple[str, str, str, int, int, float, float]] = []
    for path in files:
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            print(f"Warning: failed to parse {path.name}: {exc}")
            continue
        if not isinstance(data, list):
            continue
        for entry in data:
            model = entry.get("model_type") or path.stem
            gpu = entry.get("gpu_info") or "unknown"
            n_prompt = int(entry.get("n_prompt", 0))
            n_gen = int(entry.get("n_gen", 0))
            avg_ts = float(entry.get("avg_ts", 0.0))
            stddev_ts = float(entry.get("stddev_ts", 0.0))
            test_name = f"pp{n_prompt}" if n_gen == 0 else (f"tg{n_gen}" if n_prompt == 0 else f"pp{n_prompt}+tg{n_gen}")
            rows.append((path.name, model, gpu, n_prompt, n_gen, avg_ts, stddev_ts))

    if not rows:
        print(f"No benchmark entries found in {results_dir}")
        return

    print(f"\nBenchmark results for {run_dir}:")
    header = f"{'File':<34} {'Model':<22} {'GPU':<24} {'Test':<10} {'tok/s':>10} {'±stddev':>9}"
    print(header)
    print("-" * len(header))
    for fname, model, gpu, n_prompt, n_gen, avg_ts, stddev_ts in rows:
        test_name = f"pp{n_prompt}" if n_gen == 0 else (f"tg{n_gen}" if n_prompt == 0 else f"pp{n_prompt}+tg{n_gen}")
        print(f"{fname[:34]:<34} {model[:22]:<22} {gpu[:24]:<24} {test_name:<10} {avg_ts:10.2f} {stddev_ts:9.2f}")
