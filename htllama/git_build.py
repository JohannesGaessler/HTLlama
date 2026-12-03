from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess

from htllama.config import BackendConfig, BuildConfig, HTLlamaConfig


@dataclass
class CommitInfo:
    full_sha: str
    short_sha: str
    subject: str
    commit_date: str


def _run(
    cmd: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    print(f"+ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=cwd, env=env, text=True, check=check)


def _run_capture(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)


def ensure_repo(cfg: HTLlamaConfig) -> Path:
    cfg.workspace_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = cfg.workspace_dir / "llama.cpp"
    if (repo_dir / ".git").exists():
        return repo_dir

    cmd = ["git", "clone"]
    if cfg.build.reference_repo:
        ref = Path(cfg.build.reference_repo).expanduser()
        if ref.exists():
            cmd.extend(["--reference-if-able", str(ref)])
    cmd.extend([cfg.build.repo_url, str(repo_dir)])
    _run(cmd)
    return repo_dir


def _resolve_commit(repo_dir: Path, commit: str) -> str | None:
    res = _run_capture(["git", "rev-parse", "--verify", f"{commit}^{{commit}}"], cwd=repo_dir)
    if res.returncode == 0:
        return res.stdout.strip()
    return None


def checkout_commit(repo_dir: Path, commit: str, reference_repo: str | None = None) -> CommitInfo:
    full_sha = _resolve_commit(repo_dir, commit)
    if full_sha is None:
        _run(["git", "fetch", "--all", "--tags", "--prune"], cwd=repo_dir, check=False)
        full_sha = _resolve_commit(repo_dir, commit)

    if full_sha is None and reference_repo:
        ref = Path(reference_repo).expanduser()
        if ref.exists():
            _run(["git", "fetch", str(ref), commit], cwd=repo_dir, check=False)
            full_sha = _resolve_commit(repo_dir, commit)
            if full_sha is None:
                _run(["git", "fetch", str(ref), "--tags"], cwd=repo_dir, check=False)
                full_sha = _resolve_commit(repo_dir, commit)

    if full_sha is None:
        raise RuntimeError(f"Could not resolve llama.cpp commit/ref: {commit}")

    _run(["git", "checkout", "--force", full_sha], cwd=repo_dir)
    _run(["git", "clean", "-fdx", "-e", "build-*"], cwd=repo_dir)
    if (repo_dir / ".gitmodules").exists():
        _run(["git", "submodule", "update", "--init", "--recursive"], cwd=repo_dir)

    meta = _run_capture(
        ["git", "show", "-s", "--format=%h%n%s%n%cI", full_sha],
        cwd=repo_dir,
    )
    lines = meta.stdout.strip().splitlines()
    short_sha = lines[0] if len(lines) > 0 else full_sha[:9]
    subject = lines[1] if len(lines) > 1 else ""
    commit_date = lines[2] if len(lines) > 2 else ""
    return CommitInfo(
        full_sha=full_sha,
        short_sha=short_sha,
        subject=subject,
        commit_date=commit_date,
    )


def build_llama_bench(
    repo_dir: Path,
    builds_dir: Path,
    commit_info: CommitInfo,
    build_cfg: BuildConfig,
    backend: BackendConfig,
    rebuild: bool = False,
) -> Path:
    out_dir = builds_dir / commit_info.short_sha / backend.name
    out_bin = out_dir / "llama-bench"
    if out_bin.is_file() and not rebuild:
        print(f"Using cached llama-bench binary ({backend.name}): {out_bin}")
        return out_bin

    out_dir.mkdir(parents=True, exist_ok=True)
    cmake_build_dir = out_dir / "cmake-build"
    if rebuild and cmake_build_dir.exists():
        shutil.rmtree(cmake_build_dir)

    env = os.environ.copy()
    cmake_cmd = [
        "cmake",
        "-S",
        str(repo_dir),
        "-B",
        str(cmake_build_dir),
        f"-DCMAKE_BUILD_TYPE={build_cfg.build_type}",
        f"-DBUILD_SHARED_LIBS={'ON' if build_cfg.shared_libs else 'OFF'}",
    ]

    if backend.c_compiler:
        cmake_cmd.append(f"-DCMAKE_C_COMPILER={backend.c_compiler}")
    if backend.cxx_compiler:
        cmake_cmd.append(f"-DCMAKE_CXX_COMPILER={backend.cxx_compiler}")

    if backend.kind == "cuda":
        toolkit = Path(backend.toolkit_dir)
        nvcc = toolkit / "bin" / "nvcc"
        if not nvcc.is_file():
            raise FileNotFoundError(f"CUDA nvcc not found at {nvcc}")
        env["PATH"] = f"{toolkit / 'bin'}:{env.get('PATH', '')}"
        env["CUDAToolkit_ROOT"] = str(toolkit)
        cmake_cmd.extend(
            [
                "-DGGML_CUDA=ON",
                f"-DCMAKE_CUDA_COMPILER={nvcc}",
                f"-DCUDAToolkit_ROOT={toolkit}",
            ]
        )
        if backend.architectures:
            cmake_cmd.append(f"-DCMAKE_CUDA_ARCHITECTURES={backend.architectures}")
        if backend.cxx_compiler:
            cmake_cmd.append(f"-DCMAKE_CUDA_HOST_COMPILER={backend.cxx_compiler}")
    elif backend.kind == "rocm":
        toolkit = Path(backend.toolkit_dir)
        hip_clang = toolkit / "lib" / "llvm" / "bin" / "clang++"
        if not toolkit.is_dir():
            raise FileNotFoundError(f"ROCm toolkit not found at {toolkit}")
        env["HIP_PATH"] = str(toolkit)
        env["ROCM_PATH"] = str(toolkit)
        env["PATH"] = f"{toolkit / 'bin'}:{env.get('PATH', '')}"
        if hip_clang.is_file():
            env["HIPCXX"] = str(hip_clang)
        cmake_cmd.extend(
            [
                "-DGGML_HIP=ON",
                f"-DCMAKE_PREFIX_PATH={toolkit}",
            ]
        )
        if backend.architectures:
            cmake_cmd.append(f"-DAMDGPU_TARGETS={backend.architectures}")
    else:
        raise ValueError(f"Unsupported backend kind: {backend.kind}")

    if shutil.which("ninja"):
        cmake_cmd.extend(["-G", "Ninja"])
    if shutil.which("ccache"):
        cmake_cmd.extend(
            [
                "-DCMAKE_C_COMPILER_LAUNCHER=ccache",
                "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache",
            ]
        )
        if backend.kind == "cuda":
            cmake_cmd.append("-DCMAKE_CUDA_COMPILER_LAUNCHER=ccache")
        elif backend.kind == "rocm":
            cmake_cmd.append("-DCMAKE_HIP_COMPILER_LAUNCHER=ccache")

    cmake_cmd.extend(build_cfg.cmake_extra_args)
    cmake_cmd.extend(backend.cmake_extra_args)

    _run(cmake_cmd, env=env)

    jobs = build_cfg.jobs if build_cfg.jobs > 0 else (os.cpu_count() or 8)
    _run(
        [
            "cmake",
            "--build",
            str(cmake_build_dir),
            "--target",
            "llama-bench",
            "-j",
            str(jobs),
        ],
        env=env,
    )

    candidates = [
        cmake_build_dir / "bin" / "llama-bench",
        cmake_build_dir / "llama-bench",
    ]
    built_bin = next((p for p in candidates if p.is_file()), None)
    if built_bin is None:
        raise FileNotFoundError(
            f"Build succeeded but llama-bench binary was not found in {cmake_build_dir}"
        )

    shutil.copy2(built_bin, out_bin)
    out_bin.chmod(0o755)

    meta = {
        "full_sha": commit_info.full_sha,
        "short_sha": commit_info.short_sha,
        "subject": commit_info.subject,
        "commit_date": commit_info.commit_date,
        "backend": backend.name,
        "backend_kind": backend.kind,
        "toolkit_dir": backend.toolkit_dir,
        "architectures": backend.architectures,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "build_type": build_cfg.build_type,
        "shared_libs": build_cfg.shared_libs,
        "cmake_cmd": cmake_cmd,
    }
    (out_dir / "build_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Built llama-bench ({backend.name}) for {commit_info.short_sha}: {out_bin}")
    return out_bin
