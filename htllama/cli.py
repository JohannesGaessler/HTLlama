from __future__ import annotations

import argparse
from pathlib import Path
import sys

from htllama.condor import (
    create_run_dir,
    print_status,
    submit_benchmark_jobs,
    summarize_results,
    wait_for_cluster,
)
from htllama.config import BackendConfig, HTLlamaConfig, load_config
from htllama.git_build import build_llama_bench, checkout_commit, ensure_repo


def _apply_common_overrides(args: argparse.Namespace, cfg: HTLlamaConfig) -> None:
    if getattr(args, "cuda_arch", None):
        for b in cfg.backends.values():
            if b.kind == "cuda":
                b.architectures = args.cuda_arch
    if getattr(args, "rocm_arch", None):
        for b in cfg.backends.values():
            if b.kind == "rocm":
                b.architectures = args.rocm_arch
    if getattr(args, "jobs", None) is not None:
        cfg.build.jobs = args.jobs
    if getattr(args, "cpus", None) is not None:
        cfg.condor.request_cpus = args.cpus
    if getattr(args, "memory", None):
        cfg.condor.request_memory = args.memory
    if getattr(args, "gpus", None) is not None:
        cfg.condor.request_gpus = args.gpus
    if getattr(args, "repetitions", None) is not None:
        cfg.bench.repetitions = args.repetitions
    if getattr(args, "n_prompt", None):
        cfg.bench.n_prompt = args.n_prompt
    if getattr(args, "n_gen", None):
        cfg.bench.n_gen = args.n_gen
    if getattr(args, "ngl", None):
        cfg.bench.n_gpu_layers = args.ngl


def _resolve_backends(args: argparse.Namespace, cfg: HTLlamaConfig) -> list[BackendConfig]:
    requested = getattr(args, "backends", None) or cfg.build.default_backends
    if "all" in requested:
        return list(cfg.backends.values())
    resolved: list[BackendConfig] = []
    for name in requested:
        if name not in cfg.backends:
            available = ", ".join(cfg.backends.keys())
            raise ValueError(f"Unknown backend '{name}'. Available: {available}, all")
        resolved.append(cfg.backends[name])
    return resolved


def _add_build_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-B",
        "--backend",
        action="append",
        dest="backends",
        help="Target backend(s) to build/run: cuda, cuda11, rocm, or all (repeatable)",
    )
    parser.add_argument("--cuda-arch", help="Override CUDA architectures (e.g. 86;89;120)")
    parser.add_argument("--rocm-arch", help="Override ROCm AMDGPU targets (e.g. gfx906;gfx1030)")
    parser.add_argument("-j", "--jobs", type=int, help="Parallel build jobs")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild even if cached")


def _add_bench_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-m",
        "--model",
        action="append",
        dest="models",
        help="GGUF model filename in models_dir or absolute path (repeatable)",
    )
    parser.add_argument(
        "--gpu",
        action="append",
        dest="gpu_filters",
        help="GPU filter for HTCondor require_gpus (e.g. 'RTX 4090', repeatable)",
    )
    parser.add_argument("-r", "--repetitions", type=int, help="llama-bench repetitions")
    parser.add_argument("-p", "--n-prompt", help="llama-bench prompt tokens (-p)")
    parser.add_argument("-n", "--n-gen", help="llama-bench generation tokens (-n)")
    parser.add_argument("-ngl", help="llama-bench GPU layers (-ngl)")
    parser.add_argument("--cpus", type=int, help="HTCondor request_cpus")
    parser.add_argument("--memory", help="HTCondor request_memory (e.g. '16 GB')")
    parser.add_argument("--gpus", type=int, help="HTCondor request_gpus")
    parser.add_argument(
        "--no-check-model",
        action="store_true",
        help="Skip local existence check for model files",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate scripts and bench.sub without calling condor_submit",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Wait for HTCondor jobs to finish and print results",
    )
    parser.add_argument(
        "--bench-arg",
        action="append",
        dest="extra_bench_args",
        default=[],
        help="Extra argument passed to llama-bench (repeatable)",
    )


def _cmd_build(args: argparse.Namespace, cfg: HTLlamaConfig) -> int:
    _apply_common_overrides(args, cfg)
    backends = _resolve_backends(args, cfg)
    repo_dir = ensure_repo(cfg)
    commit_info = checkout_commit(repo_dir, args.commit, cfg.build.reference_repo)
    print(f"Checked out {commit_info.short_sha} ({commit_info.full_sha}): {commit_info.subject}")
    for backend in backends:
        build_llama_bench(
            repo_dir, cfg.builds_dir, commit_info, cfg.build, backend, rebuild=args.rebuild
        )
    return 0


def _add_compare_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--compare-arg",
        action="append",
        dest="compare_args",
        default=[],
        help="Extra argument passed to compare-llama-bench.py (repeatable)",
    )


def _run_commits(
    commits: list[str],
    args: argparse.Namespace,
    cfg: HTLlamaConfig,
    wait: bool,
) -> int:
    _apply_common_overrides(args, cfg)
    backends = _resolve_backends(args, cfg)
    repo_dir = ensure_repo(cfg)

    targets = []
    label_commits = []
    for commit in commits:
        commit_info = checkout_commit(repo_dir, commit, cfg.build.reference_repo)
        print(f"Checked out {commit_info.short_sha} ({commit_info.full_sha}): {commit_info.subject}")
        label_commits.append(commit_info.short_sha)
        for backend in backends:
            llama_bench_bin = build_llama_bench(
                repo_dir, cfg.builds_dir, commit_info, cfg.build, backend, rebuild=args.rebuild
            )
            targets.append((commit_info, backend, llama_bench_bin))

    models = args.models if args.models else cfg.bench.default_models
    label = "_vs_".join(label_commits)
    run_dir = create_run_dir(cfg.runs_dir, label)
    cluster_id, submit_file = submit_benchmark_jobs(
        run_dir=run_dir,
        targets=targets,
        models=models,
        condor_cfg=cfg.condor,
        bench_cfg=cfg.bench,
        gpu_filters=args.gpu_filters,
        extra_bench_args=args.extra_bench_args,
        check_models=not args.no_check_model,
        dry_run=args.dry_run,
        auto_pin_gpus=(len(commits) == 2 and not args.gpu_filters),
    )
    print(f"Run directory: {run_dir}")
    print(f"Submit file:   {submit_file}")

    if args.dry_run:
        return 0

    if wait and cluster_id is not None:
        print(f"Waiting for HTCondor cluster {cluster_id}...")
        rc = wait_for_cluster(cfg.condor.condor_dir, run_dir, cluster_id)
        if rc != 0:
            print(f"condor_wait exited with status {rc}", file=sys.stderr)
            return rc
        return summarize_results(
            run_dir,
            repo_dir=repo_dir,
            compare_args=getattr(args, "compare_args", None),
        )
    return 0


def _cmd_run(args: argparse.Namespace, cfg: HTLlamaConfig) -> int:
    commits = [args.commit]
    if args.compare_commit:
        commits.append(args.compare_commit)
    return _run_commits(commits, args, cfg, wait=args.wait)


def _cmd_compare(args: argparse.Namespace, cfg: HTLlamaConfig) -> int:
    return _run_commits(
        [args.baseline, args.compare],
        args,
        cfg,
        wait=not args.no_wait,
    )


def _cmd_status(args: argparse.Namespace, cfg: HTLlamaConfig) -> int:
    return print_status(cfg.condor.condor_dir, args.cluster_id)


def _cmd_results(args: argparse.Namespace, cfg: HTLlamaConfig) -> int:
    target = Path(args.run_dir)
    if not target.exists():
        candidate = cfg.runs_dir / args.run_dir
        if candidate.exists():
            target = candidate
        else:
            print(f"Run directory not found: {args.run_dir}", file=sys.stderr)
            return 1
    repo_dir = cfg.workspace_dir / "llama.cpp"
    return summarize_results(
        target,
        repo_dir=repo_dir if repo_dir.exists() else None,
        compare_args=args.compare_args,
    )


def _cmd_models(_args: argparse.Namespace, cfg: HTLlamaConfig) -> int:
    models_dir = Path(cfg.bench.models_dir)
    if not models_dir.is_dir():
        print(f"Models directory not found: {models_dir}", file=sys.stderr)
        return 1
    ggufs = sorted(models_dir.glob("*.gguf"))
    for p in ggufs:
        try:
            size_gb = p.stat().st_size / (1024**3)
            print(f"{p.name:<55} {size_gb:7.2f} GiB")
        except OSError:
            print(f"{p.name:<55} (broken symlink)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="htllama",
        description="Checkout, CUDA-compile, and benchmark llama.cpp commits via HTCondor",
    )
    parser.add_argument("--config", help="Path to htllama.toml config file")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Checkout commit(s), build CUDA llama-bench, and submit HTCondor jobs")
    p_run.add_argument("commit", help="llama.cpp commit SHA, tag, or branch (baseline if second commit is given)")
    p_run.add_argument("compare_commit", nargs="?", help="Optional second commit to compare against the first")
    _add_build_flags(p_run)
    _add_bench_flags(p_run)
    _add_compare_flags(p_run)
    p_run.set_defaults(func=_cmd_run)

    p_compare = sub.add_parser("compare", help="Benchmark two commits on HTCondor and compare with compare-llama-bench.py")
    p_compare.add_argument("baseline", help="Baseline llama.cpp commit SHA, tag, or branch")
    p_compare.add_argument("compare", help="Commit to compare against baseline")
    _add_build_flags(p_compare)
    _add_bench_flags(p_compare)
    _add_compare_flags(p_compare)
    p_compare.add_argument(
        "--no-wait",
        action="store_true",
        help="Submit jobs and exit without waiting for compare-llama-bench.py",
    )
    p_compare.set_defaults(func=_cmd_compare)

    p_build = sub.add_parser("build", help="Checkout commit and build CUDA llama-bench only")
    p_build.add_argument("commit", help="llama.cpp commit SHA, tag, or branch")
    _add_build_flags(p_build)
    p_build.set_defaults(func=_cmd_build)

    p_status = sub.add_parser("status", help="Show HTCondor job queue status")
    p_status.add_argument("cluster_id", nargs="?", type=int, help="Optional HTCondor cluster ID")
    p_status.set_defaults(func=_cmd_status)

    p_results = sub.add_parser("results", help="Summarize or compare benchmark JSON results for a run directory")
    p_results.add_argument("run_dir", help="Path or name of run directory under runs/")
    _add_compare_flags(p_results)
    p_results.set_defaults(func=_cmd_results)

    p_models = sub.add_parser("models", help="List GGUF models in models_dir")
    p_models.set_defaults(func=_cmd_models)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    return int(args.func(args, cfg))
