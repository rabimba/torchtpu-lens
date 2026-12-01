"""TorchTPU environment hygiene, persistent compilation caches, and safe topology probing.

Designed for Google Colab TPU runtimes (v2-8, v5e-1, v6e-1) as well as Cloud TPU VMs:
1. Uses PyTorch's public `torch.accelerator` API (avoiding internal-only `torch.tpu.*`
   availability helpers that raise when invoked from user code).
2. Configures persistent XLA, JAX, and TorchTPU Tier-3 compilation caches on disk so
   re-running cells or scripts avoids cold recompilation stalls.
3. Snapshots TorchDynamo and TorchTPU XLA compilation counters to measure recompiles
   across dynamic vs. static-bucketed execution modes.
"""

from __future__ import annotations

import dataclasses
import os
import platform
import shutil
import socket
from pathlib import Path
from typing import Any


@dataclasses.dataclass(frozen=True)
class TPUTopology:
    """Detected TPU runtime topology and HBM capacity."""

    chip_count: int
    device_kind: str
    hbm_bytes_per_chip: int
    backend_provider: str
    hostname: str
    python_version: str
    is_colab: bool

    @property
    def hbm_gb_per_chip(self) -> float:
        return round(self.hbm_bytes_per_chip / (1024**3), 2)

    @property
    def total_hbm_gb(self) -> float:
        return round((self.hbm_bytes_per_chip * self.chip_count) / (1024**3), 2)

    def to_dict(self) -> dict[str, Any]:
        data = dataclasses.asdict(self)
        data["hbm_gb_per_chip"] = self.hbm_gb_per_chip
        data["total_hbm_gb"] = self.total_hbm_gb
        return data


def is_colab_runtime() -> bool:
    """Return True when running inside Google Colab."""
    return "COLAB_RELEASE_TAG" in os.environ or Path("/content").is_dir()


def ensure_persistent_cache_env(cache_base: str | Path | None = None) -> dict[str, str]:
    """Configure persistent XLA, JAX, and TorchTPU caches on writable fast storage."""
    if cache_base is not None:
        root = Path(cache_base)
    elif os.environ.get("TORCHTPU_LENS_CACHE_DIR"):
        root = Path(os.environ["TORCHTPU_LENS_CACHE_DIR"])
    else:
        candidates = [
            Path("/content/torchtpu_lens_cache"),
            Path("/mnt/localssd/torchtpu_lens_cache"),
            Path("/tmp/torchtpu_lens_cache"),
        ]
        root = candidates[-1]
        for cand in candidates:
            if cand.parent.exists() and os.access(cand.parent, os.W_OK):
                root = cand
                break

    env_map = {
        "TORCHTPU_LENS_CACHE_DIR": str(root),
        "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": os.environ.get(
            "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT", str(root / "tier3_pjrt_cache")
        ),
        "XLA_CACHE_DIR": os.environ.get("XLA_CACHE_DIR", str(root / "xla_cache")),
        "JAX_COMPILATION_CACHE_DIR": os.environ.get(
            "JAX_COMPILATION_CACHE_DIR", str(root / "jax_cache")
        ),
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": os.environ.get(
            "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0"
        ),
        "TORCHINDUCTOR_CACHE_DIR": os.environ.get(
            "TORCHINDUCTOR_CACHE_DIR", str(root / "torchinductor_cache")
        ),
        "PJRT_DEVICE": os.environ.get("PJRT_DEVICE", "TPU"),
    }

    for key, val in env_map.items():
        os.environ[key] = val
        if key.endswith(("_DIR", "_ROOT")):
            Path(val).mkdir(parents=True, exist_ok=True)

    # Colab / container /dev/shm is often small (64 MiB); symlink torch_tpu_cache if writable.
    shm_dir = Path("/dev/shm")
    shm_cache = shm_dir / "torch_tpu_cache"
    target_shm_cache = root / "torch_tpu_shm_cache"
    target_shm_cache.mkdir(parents=True, exist_ok=True)
    if shm_dir.exists() and os.access(shm_dir, os.W_OK) and not shm_cache.is_symlink():
        try:
            if shm_cache.exists():
                shutil.rmtree(shm_cache, ignore_errors=True)
            shm_cache.symlink_to(target_shm_cache)
        except OSError:
            pass

    return env_map


def _estimate_hbm_bytes_from_kind(kind: str) -> int:
    lowered = kind.lower()
    if "v6" in lowered:
        return 32 * (1024**3)
    if "v5" in lowered:
        return 16 * (1024**3)
    if "v3" in lowered:
        return 16 * (1024**3)
    if "v2" in lowered:
        return 8 * (1024**3)
    return 16 * (1024**3)


def probe_tpu_topology(strict: bool = False) -> TPUTopology | None:
    """Detect active TPU topology via `torch.accelerator` or `jax.devices()`."""
    hostname = socket.gethostname()
    py_ver = platform.python_version()
    colab = is_colab_runtime()

    try:
        import torch

        try:
            import torch_tpu  # noqa: F401
        except ImportError:
            pass

        if hasattr(torch, "accelerator") and torch.accelerator.is_available():
            accel = torch.accelerator.current_accelerator()
            if getattr(accel, "type", "") == "tpu":
                count = int(torch.accelerator.device_count())
                kind = os.environ.get("TPU_ACCELERATOR_TYPE", "") or "Cloud TPU (torch_tpu)"
                hbm_bytes = 0
                tpu_mod = getattr(torch, "tpu", None)
                if tpu_mod is not None:
                    if hasattr(tpu_mod, "get_device_name"):
                        try:
                            kind = str(tpu_mod.get_device_name(0))
                        except Exception:
                            pass
                    if hasattr(tpu_mod, "get_device_properties"):
                        try:
                            props = tpu_mod.get_device_properties(0)
                            if getattr(props, "name", None):
                                kind = str(props.name)
                            if int(getattr(props, "total_memory", 0) or 0) > 0:
                                hbm_bytes = int(props.total_memory)
                        except Exception:
                            pass
                if hbm_bytes <= 0:
                    hbm_bytes = _estimate_hbm_bytes_from_kind(kind)
                return TPUTopology(
                    chip_count=max(count, 1),
                    device_kind=kind,
                    hbm_bytes_per_chip=hbm_bytes,
                    backend_provider="torch_tpu",
                    hostname=hostname,
                    python_version=py_ver,
                    is_colab=colab,
                )
    except Exception:
        pass

    try:
        import jax

        tpu_devs = [d for d in jax.devices() if getattr(d, "platform", "") == "tpu"]
        if tpu_devs:
            kind = str(getattr(tpu_devs[0], "device_kind", "TPU"))
            hbm_bytes = 0
            if hasattr(tpu_devs[0], "memory_stats"):
                try:
                    stats = tpu_devs[0].memory_stats() or {}
                    hbm_bytes = int(stats.get("bytes_limit", 0))
                except Exception:
                    hbm_bytes = 0
            if hbm_bytes <= 0:
                hbm_bytes = _estimate_hbm_bytes_from_kind(kind)
            return TPUTopology(
                chip_count=len(tpu_devs),
                device_kind=kind,
                hbm_bytes_per_chip=hbm_bytes,
                backend_provider="jax_tpu",
                hostname=hostname,
                python_version=py_ver,
                is_colab=colab,
            )
    except Exception:
        pass

    if strict:
        raise RuntimeError(
            f"No TPU device detected on host '{hostname}'. "
            "In Google Colab, switch Runtime -> Change runtime type -> TPU."
        )
    return None


def synchronize_device(device: Any) -> None:
    """Synchronize accelerator execution safely across TPU, CUDA, or CPU."""
    import torch

    dev_type = getattr(device, "type", str(device))
    if dev_type == "tpu" and hasattr(torch, "accelerator") and torch.accelerator.is_available():
        torch.accelerator.synchronize()
    elif dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def snapshot_compile_counts() -> dict[str, int]:
    """Read TorchDynamo frame compile count and TorchTPU executable count."""
    metrics = {
        "dynamo_unique_graphs": 0,
        "tpu_backend_executables": 0,
    }
    try:
        import torch._dynamo.utils as dynamo_utils

        counters = getattr(dynamo_utils, "counters", None)
        if counters and "stats" in counters:
            metrics["dynamo_unique_graphs"] = int(counters["stats"].get("unique_graphs", 0))
    except Exception:
        pass

    try:
        from torch._dynamo.backends.registry import lookup_backend

        tpu_backend = lookup_backend("tpu")
        num_exec = getattr(tpu_backend, "_num_compiled_executables", None)
        if isinstance(num_exec, int):
            metrics["tpu_backend_executables"] = num_exec
    except Exception:
        pass

    return metrics


def total_compile_metric(snapshot: dict[str, int]) -> int:
    """Return the primary XLA/Dynamo compilation count from a snapshot."""
    return max(
        int(snapshot.get("tpu_backend_executables", 0)),
        int(snapshot.get("dynamo_unique_graphs", 0)),
    )
