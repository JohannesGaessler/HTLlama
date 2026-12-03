from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tomllib
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class CondorConfig:
    condor_dir: str = "/opt/condor"
    request_cpus: int = 8
    request_memory: str = "16 GB"
    request_disk: str = "2 GB"
    request_gpus: int = 1
    gpu_filter: str | None = None
    extra_submit_lines: list[str] = field(default_factory=list)


@dataclass
class BackendConfig:
    name: str = "cuda"
    kind: str = "cuda"  # "cuda" or "rocm"
    toolkit_dir: str = "/opt/cuda"
    architectures: str = "86;89;120"
    c_compiler: str | None = None
    cxx_compiler: str | None = None
    require_gpus: str = "true"
    cmake_extra_args: list[str] = field(default_factory=list)


def _default_backends() -> dict[str, BackendConfig]:
    return {
        "cuda": BackendConfig(
            name="cuda",
            kind="cuda",
            toolkit_dir="/opt/cuda",
            architectures="86;89;120",
            require_gpus="NvidiaDriver =!= UNDEFINED && Capability >= 7.5",
        ),
        "cuda11": BackendConfig(
            name="cuda11",
            kind="cuda",
            toolkit_dir="/opt/cuda-11.7",
            architectures="61;70;75;80;86",
            c_compiler="gcc-11",
            cxx_compiler="g++-11",
            require_gpus="NvidiaDriver =!= UNDEFINED && Capability >= 6.0 && Capability < 8.9",
            cmake_extra_args=["-DGGML_CUDA_NCCL=OFF"],
        ),
        "rocm": BackendConfig(
            name="rocm",
            kind="rocm",
            toolkit_dir="/opt/rocm",
            architectures="gfx906;gfx1030",
            require_gpus="Rocm =!= UNDEFINED",
        ),
    }


@dataclass
class BuildConfig:
    repo_url: str = "https://github.com/ggml-org/llama.cpp.git"
    reference_repo: str | None = "/home/johannesg/Projects/llama.cpp"
    cuda_architectures: str = "86;89;120"
    build_type: str = "Release"
    shared_libs: bool = False
    cmake_extra_args: list[str] = field(default_factory=list)
    jobs: int = 0
    default_backends: list[str] = field(default_factory=lambda: ["cuda"])


@dataclass
class BenchConfig:
    models_dir: str = "/opt/models"
    default_models: list[str] = field(default_factory=lambda: ["qwen_3-1b-q4_0.gguf"])
    repetitions: int = 5
    n_prompt: str = "512"
    n_gen: str = "128"
    n_gpu_layers: str = "99"
    extra_args: list[str] = field(default_factory=list)


@dataclass
class HTLlamaConfig:
    workspace_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "workspaces")
    builds_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "builds")
    runs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "runs")
    condor: CondorConfig = field(default_factory=CondorConfig)
    build: BuildConfig = field(default_factory=BuildConfig)
    bench: BenchConfig = field(default_factory=BenchConfig)
    backends: dict[str, BackendConfig] = field(default_factory=_default_backends)


def _merge_dataclass(instance: Any, data: dict[str, Any]) -> Any:
    for key, value in data.items():
        if hasattr(instance, key):
            setattr(instance, key, value)
    return instance


def load_config(config_path: str | Path | None = None) -> HTLlamaConfig:
    cfg = HTLlamaConfig()
    candidates: list[Path] = []
    if config_path is not None:
        candidates.append(Path(config_path))
    else:
        candidates.append(Path.cwd() / "htllama.toml")
        candidates.append(PROJECT_ROOT / "htllama.toml")

    chosen: Path | None = None
    for candidate in candidates:
        if candidate.is_file():
            chosen = candidate
            break

    if chosen is None:
        return cfg

    with chosen.open("rb") as f:
        raw = tomllib.load(f)

    if "workspace_dir" in raw:
        cfg.workspace_dir = Path(raw["workspace_dir"]).expanduser()
    if "builds_dir" in raw:
        cfg.builds_dir = Path(raw["builds_dir"]).expanduser()
    if "runs_dir" in raw:
        cfg.runs_dir = Path(raw["runs_dir"]).expanduser()

    if "condor" in raw and isinstance(raw["condor"], dict):
        _merge_dataclass(cfg.condor, raw["condor"])
    if "build" in raw and isinstance(raw["build"], dict):
        _merge_dataclass(cfg.build, raw["build"])
    if "bench" in raw and isinstance(raw["bench"], dict):
        _merge_dataclass(cfg.bench, raw["bench"])
    if "backends" in raw and isinstance(raw["backends"], dict):
        for bname, bdata in raw["backends"].items():
            if not isinstance(bdata, dict):
                continue
            if bname in cfg.backends:
                _merge_dataclass(cfg.backends[bname], bdata)
            else:
                bcfg = BackendConfig(name=bname)
                _merge_dataclass(bcfg, bdata)
                cfg.backends[bname] = bcfg

    return cfg
