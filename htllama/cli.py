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
from htllama.config import HTLlamaConfig, load_config
from htllama.git_build import build_llama_bench, checkout_commit, ensure_repo


def _apply_common_overrides(args: argparse.Namespace, cfg: HTLlamaConfig) -> None:
    if getattr(args, "cuda_arch", None):
        cfg.build.cuda_architectures = args.cuda_arch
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


def _add_build_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cuda-arch", help="CMake CUDA architectures (e.g. 86;89;120)")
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
    repo_dir = ensure_repo(cfg)
    commit_info = checkout_commit(repo_dir, args.commit, cfg.build.reference_repo)
    print(f"Checked out {commit_info.short_sha} ({commit_info.full_sha}): {commit_info.subject}")
    build_llama_bench(repo_dir, cfg.builds_dir, commit_info, cfg.build, rebuild=args.rebuild)
    return 0


def _cmd_run(args: argparse.Namespace, cfg: HTLlamaConfig) -> int:
    _apply_common_overrides(args, cfg)
    repo_dir = ensure_repo(cfg)
    commit_info = checkout_commit(repo_dir, args.commit, cfg.build.reference_repo)
    print(f"Checked out {commit_info.short_sha} ({commit_info.full_sha}): {commit_info.subject}")
    llama_bench_bin = build_llama_bench(
        repo_dir, cfg.builds_dir, commit_info, cfg.build, rebuild=args.rebuild
    )

    models = args.models if args.models else cfg.bench.default_models
    run_dir = create_run_dir(cfg.runs_dir, commit_info.short_sha)
    cluster_id, submit_file = submit_benchmark_jobs(
        run_dir=run_dir,
        llama_bench_bin=llama_bench_bin,
        commit_info=commit_info,
        models=models,
        condor_cfg=cfg.condor,
        bench_cfg=cfg.bench,
        gpu_filters=args.gpu_filters,
        extra_bench_args=args.extra_bench_args,
        check_models=not args.no_check_model,
        dry_run=args.dry_run,
    )
    print(f"Run directory: {run_dir}")
    print(f"Submit file:   {submit_file}")

    if args.dry_run:
        return 0

    if args.wait and cluster_id is not None:
        print(f"Waiting for HTCondor cluster {cluster_id}...")
        rc = wait_for_cluster(cfg.condor.condor_dir, run_dir, cluster_id)
        if rc != 0:
            print(f"condor_wait exited with status {rc}", file=sys.stderr)
            return rc
        summarize_results(run_dir)
    return 0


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
    summarize_results(target)
    return 0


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

    p_run = sub.add_parser("run", help="Checkout commit, build CUDA llama-bench, and submit HTCondor jobs")
    p_run.add_argument("commit", help="llama.cpp commit SHA, tag, or branch")
    _add_build_flags(p_run)
    _add_bench_flags(p_run)
    p_run.set_defaults(func=_cmd_run)

    p_build = sub.add_parser("build", help="Checkout commit and build CUDA llama-bench only")
    p_build.add_argument("commit", help="llama.cpp commit SHA, tag, or branch")
    _add_build_flags(p_build)
    p_build.set_defaults(func=_cmd_build)

    p_status = sub.add_parser("status", help="Show HTCondor job queue status")
    p_status.add_argument("cluster_id", nargs="?", type=int, help="Optional HTCondor cluster ID")
    p_status.set_defaults(func=_cmd_status)

    p_results = sub.add_parser("results", help="Summarize benchmark JSON results for a run directory")
    p_results.add_argument("run_dir", help="Path or name of run directory under runs/")
    p_results.set_defaults(func=_cmd_results)

    p_models = sub.add_parser("models", help="List GGUF models in models_dir")
    p_models.set_defaults(func=_cmd_models)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    return int(args.func(args, cfg))
