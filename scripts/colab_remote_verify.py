"""Remote verification script executed on a live Colab TPU VM via `colab exec -f`.

Unpacks `/content/torchtpu_lens_bundle.tar.gz`, installs `torchtpu-lens` (and
`torch_tpu` if absent), runs `doctor`, `pytest -m tpu_required`, 4-mode serving,
8-step BF16 LoRA fine-tuning, and live `.xplane.pb` XProf trace capture.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import traceback
from pathlib import Path
from typing import Any

BUNDLE_PATH = Path("/content/torchtpu_lens_bundle.tar.gz")
WORK_DIR = Path("/content/torchtpu-lens")
ARTIFACTS_DIR = Path("/content/torchtpu_lens_artifacts")


def _run_cmd(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    print(f"[colab_remote] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, text=True, capture_output=True, check=False)
    if proc.stdout:
        print(proc.stdout, flush=True)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, flush=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc


def _unpack_and_install() -> dict[str, Any]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if BUNDLE_PATH.exists():
        if WORK_DIR.exists():
            shutil.rmtree(WORK_DIR)
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        with tarfile.open(BUNDLE_PATH, "r:gz") as tf:
            tf.extractall(WORK_DIR)
        print(f"[colab_remote] Unpacked bundle to {WORK_DIR}", flush=True)

    src_dir = str(WORK_DIR / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    probe_before: dict[str, Any] = {"python": sys.version}
    for mod in ("torch", "torch_tpu", "jax", "transformers", "peft", "gradio"):
        try:
            m = __import__(mod)
            probe_before[mod] = getattr(m, "__version__", "installed")
        except ImportError as exc:
            probe_before[mod] = f"missing ({exc})"
    print("[colab_remote] Preinstalled probe:", json.dumps(probe_before, indent=2), flush=True)

    # Install only missing runtime deps + editable torchtpu-lens with --no-deps
    # so Colab's preinstalled torch / torch_tpu / jax / transformers pins stay intact.
    missing_pkgs: list[str] = []
    for mod_name, pkg_name in (("peft", "peft"), ("gradio", "gradio"), ("pytest", "pytest")):
        try:
            __import__(mod_name)
        except ImportError:
            missing_pkgs.append(pkg_name)
    if missing_pkgs:
        _run_cmd([sys.executable, "-m", "pip", "install", "-q", *missing_pkgs], check=False)

    _run_cmd(
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-build-isolation", "-e", str(WORK_DIR)],
        check=False,
    )

    try:
        import torch_tpu  # noqa: F401
    except ImportError:
        print("[colab_remote] Attempting torch_tpu install...", flush=True)
        _run_cmd([sys.executable, "-m", "pip", "install", "-q", "torch_tpu"], check=False)

    return probe_before


def main() -> None:
    os.environ.setdefault("TORCHTPU_LENS_CACHE_DIR", "/content/torchtpu_lens_cache")
    probe_before = _unpack_and_install()

    from torchtpu_lens.env_hygiene import ensure_persistent_cache_env, probe_tpu_topology
    from torchtpu_lens.lora_trainer import TPULoRATrainer
    from torchtpu_lens.model_registry import PRIMARY_GEMMA4_MODEL
    from torchtpu_lens.serving_engine import SUPPORTED_MODES, TPUServingEngine

    cache_env = ensure_persistent_cache_env()
    topo = probe_tpu_topology(strict=False)
    summary: dict[str, Any] = {
        "probe_before": probe_before,
        "cache_dir": cache_env["TORCHTPU_LENS_CACHE_DIR"],
        "topology": topo.to_dict() if topo else None,
        "tpu_pytest_exit_code": None,
        "serving_runs": [],
        "lora_steps": [],
        "lora_compare": {},
        "xprof_summary": None,
        "errors": [],
    }

    # 1. Run live TPU pytest gate IN-PROCESS so it shares the active Jupyter kernel's
    #    initialized libtpu/VFIO device lock instead of colliding in a child subprocess.
    import pytest

    pytest_args = ["-v", "-m", "tpu_required", str(WORK_DIR / "tests")]
    summary["tpu_pytest_exit_code"] = int(pytest.main(pytest_args))

    if topo is None:
        summary["errors"].append("No TPU topology detected in Colab runtime.")
        (ARTIFACTS_DIR / "e2e_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
        return

    # 2. Serving 4-mode comparison (dynamic vs static 128-buckets vs Pallas)
    try:
        requested = os.environ.get("TORCHTPU_LENS_MODEL", PRIMARY_GEMMA4_MODEL)
        engine = TPUServingEngine(requested_model=requested, demo_offline=False, trace_dir=ARTIFACTS_DIR / "traces")
        summary["resolved_model"] = {
            "requested": engine.resolved.requested_model,
            "active": engine.resolved.active_model,
            "used_fallback": engine.resolved.used_fallback,
            "reason": engine.resolved.reason,
        }

        prompts = [
            ("compile_dynamic", "Explain TPU systolic arrays in one sentence."),
            ("compile_dynamic", "Explain why dynamic tensor shapes cause XLA graph recompilations in two short sentences."),
            ("compile_static", "Explain TPU systolic arrays in one sentence."),
            ("compile_static", "Explain why static 128-aligned bucketing avoids XLA recompilations in two short sentences."),
            ("compile_static_pallas", "List two benefits of VMEM tiling on Google TPUs."),
        ]
        for mode, prompt in prompts:
            if mode not in SUPPORTED_MODES:
                continue
            rec = engine.generate(prompt, mode=mode, max_new_tokens=10, temperature=0.0)
            summary["serving_runs"].append(
                {
                    "mode": rec.mode,
                    "prompt_tokens": rec.prompt_tokens,
                    "bucket_tokens": rec.bucket_tokens,
                    "generated_tokens": rec.generated_tokens,
                    "ttft_ms": rec.ttft_ms,
                    "tpot_ms": rec.tpot_ms,
                    "tokens_per_sec": rec.tokens_per_sec,
                    "compile_delta": rec.compile_delta,
                    "total_compiles": rec.total_compiles,
                }
            )

        # 3. 4-step BF16 LoRA fine-tuning smoke on Colab TPU
        trainer = TPULoRATrainer(engine)
        for step_rec in trainer.train_steps(num_steps=4, max_seq_len=128, lora_r=8):
            summary["lora_steps"].append(
                {
                    "step": step_rec.step,
                    "loss": step_rec.loss,
                    "step_ms": step_rec.step_ms,
                    "compile_delta": step_rec.compile_delta,
                }
            )
        base_out, lora_out = trainer.compare_before_after("Summarize in 1 line: Static bucketing.", max_new_tokens=16)
        summary["lora_compare"] = {"base": base_out, "lora": lora_out}

        # 4. Live .xplane.pb XProf capture
        xprof = engine.capture_xprof_summary("Briefly summarize how Pallas jax_op works.")
        summary["xprof_summary"] = xprof
        traces = sorted((ARTIFACTS_DIR / "traces").rglob("*.xplane.pb*"))
        if traces:
            target_trace = ARTIFACTS_DIR / traces[-1].name
            shutil.copy2(traces[-1], target_trace)
            summary["captured_trace_file"] = target_trace.name
    except Exception as exc:
        summary["errors"].append(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")

    (ARTIFACTS_DIR / "e2e_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[colab_remote] Summary written to", ARTIFACTS_DIR / "e2e_summary.json", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
