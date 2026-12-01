"""Zero-recompile static-bucket serving engine for Gemma 4 / Qwen3 on TorchTPU."""

from __future__ import annotations

import dataclasses
import os
import time
from pathlib import Path
from typing import Any

import torch

from torchtpu_lens.env_hygiene import (
    ensure_persistent_cache_env,
    probe_tpu_topology,
    snapshot_compile_counts,
    synchronize_device,
    total_compile_metric,
)
from torchtpu_lens.model_registry import PRIMARY_GEMMA4_MODEL, get_hf_token, resolve_model_choice
from torchtpu_lens.pallas_sampler import (
    align_up,
    pallas_fused_sample,
    pytorch_reference_sample,
)
from torchtpu_lens.xprof_lite import build_synthetic_xplane_bytes, parse_xplane_file, parse_xspace_bytes

SUPPORTED_MODES = (
    "eager",
    "compile_dynamic",
    "compile_static",
    "compile_static_pallas",
)

STATIC_PROMPT_BUCKETS = (128, 256, 512, 1024)


@dataclasses.dataclass
class GenerationTelemetry:
    """Per-turn generation outputs and TorchTPU compilation/latency telemetry."""

    mode: str
    model_id: str
    prompt_tokens: int
    bucket_tokens: int
    generated_tokens: int
    ttft_ms: float
    tpot_ms: float
    total_ms: float
    tokens_per_sec: float
    compile_delta: int
    total_compiles: int
    output_text: str
    backend_note: str


def select_static_bucket(prompt_len: int, max_new_tokens: int) -> int:
    """Choose the smallest 128-aligned static sequence bucket fitting prompt + generation."""
    needed = max(prompt_len + max_new_tokens, 128)
    for bucket in STATIC_PROMPT_BUCKETS:
        if needed <= bucket:
            return bucket
    return align_up(needed, 128)


class TPUServingEngine:
    """Manages model loading and 4-mode TorchTPU serving with static-bucket compile control."""

    def __init__(
        self,
        requested_model: str = PRIMARY_GEMMA4_MODEL,
        demo_offline: bool = False,
        trace_dir: str | Path | None = None,
    ) -> None:
        ensure_persistent_cache_env()
        self.resolved = resolve_model_choice(requested_model, check_hub=not demo_offline)
        self.model_id = self.resolved.active_model
        self.demo_offline = demo_offline
        self.trace_dir = Path(trace_dir or (Path(os.environ["TORCHTPU_LENS_CACHE_DIR"]) / "traces"))
        self.trace_dir.mkdir(parents=True, exist_ok=True)

        self.topology = probe_tpu_topology(strict=False)
        if not demo_offline and self.topology is None:
            raise RuntimeError(
                "No TPU detected. Run on a Colab TPU runtime or pass --demo-offline for UI preview."
            )

        self.device = torch.device("tpu") if (self.topology and not demo_offline) else torch.device("cpu")
        self.tokenizer: Any = None
        self.model: Any = None
        self._compiled_forward: Any = None
        self._history: list[GenerationTelemetry] = []
        self._demo_seen_lengths: set[int] = set()
        self._demo_seen_buckets: set[int] = set()
        self._demo_total_compiles = 0

    def ensure_loaded(self) -> str:
        """Load tokenizer and BF16 model weights onto TPU (skipped in --demo-offline mode)."""
        if self.demo_offline:
            return f"[Offline UI Preview] Simulating telemetry for {self.model_id}"
        if self.model is not None:
            return f"Loaded {self.model_id} on {self.device}"

        from transformers import AutoModelForCausalLM, AutoTokenizer

        token = get_hf_token()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, token=token)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id or 0

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16,
            token=token,
        ).to(self.device)
        self.model.eval()
        return f"Loaded {self.model_id} (bfloat16) on {self.device}"

    def invalidate_compiled_cache(self) -> None:
        """Reset cached compiled forward (e.g., after attaching LoRA adapters)."""
        self._compiled_forward = None

    def _get_compiled_forward(self) -> Any:
        if self._compiled_forward is None:
            self._compiled_forward = torch.compile(self.model.forward, backend="tpu")
        return self._compiled_forward

    def generate(
        self,
        prompt: str,
        mode: str = "compile_static_pallas",
        max_new_tokens: int = 32,
        temperature: float = 0.0,
    ) -> GenerationTelemetry:
        """Run one generation request in the chosen mode and return live telemetry."""
        if mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Choose from {SUPPORTED_MODES}")

        if self.demo_offline:
            return self._generate_demo_offline(prompt, mode, max_new_tokens)

        self.ensure_loaded()
        enc = self.tokenizer(prompt, return_tensors="pt")
        prompt_ids = enc["input_ids"].to(self.device)
        prompt_len = int(prompt_ids.shape[1])
        use_static = mode in ("compile_static", "compile_static_pallas")
        use_pallas = mode == "compile_static_pallas"

        bucket = select_static_bucket(prompt_len, max_new_tokens) if use_static else prompt_len
        forward_fn = self.model.forward if mode == "eager" else self._get_compiled_forward()

        before_compiles = total_compile_metric(snapshot_compile_counts())
        ctrl = torch.tensor(
            [float(temperature), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32,
            device=self.device,
        )

        t0 = time.perf_counter()
        ttft_ms = 0.0
        generated_ids: list[int] = []

        if use_static:
            pad_id = int(self.tokenizer.pad_token_id or 0)
            seq_buf = torch.full((1, bucket), pad_id, dtype=torch.long, device=self.device)
            seq_buf[:, :prompt_len] = prompt_ids
            attn_mask = torch.zeros((1, bucket), dtype=torch.long, device=self.device)
            attn_mask[:, :prompt_len] = 1
            cur_pos = prompt_len
        else:
            seq_buf = prompt_ids
            attn_mask = torch.ones_like(prompt_ids)
            cur_pos = prompt_len

        with torch.no_grad():
            for step in range(max_new_tokens):
                if use_static and cur_pos >= bucket:
                    break
                out = forward_fn(input_ids=seq_buf, attention_mask=attn_mask, use_cache=False)
                logits_step = out.logits[:, cur_pos - 1, :]
                noise = -torch.log(
                    -torch.log(torch.rand_like(logits_step, dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6))
                )
                if use_pallas:
                    sampled = pallas_fused_sample(logits_step, noise, ctrl)
                else:
                    sampled = pytorch_reference_sample(logits_step, noise, ctrl)

                next_tok = int(sampled.token_ids[0].to("cpu").item())
                synchronize_device(self.device)
                if step == 0:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                generated_ids.append(next_tok)

                if next_tok == self.tokenizer.eos_token_id:
                    break

                if use_static:
                    seq_buf[0, cur_pos] = next_tok
                    attn_mask[0, cur_pos] = 1
                    cur_pos += 1
                else:
                    next_tensor = torch.tensor([[next_tok]], dtype=torch.long, device=self.device)
                    seq_buf = torch.cat([seq_buf, next_tensor], dim=1)
                    attn_mask = torch.cat(
                        [attn_mask, torch.ones((1, 1), dtype=torch.long, device=self.device)],
                        dim=1,
                    )
                    cur_pos += 1

        total_ms = (time.perf_counter() - t0) * 1000.0
        after_compiles = total_compile_metric(snapshot_compile_counts())
        compile_delta = max(0, after_compiles - before_compiles)

        n_gen = max(len(generated_ids), 1)
        decode_ms = max(total_ms - ttft_ms, 0.1)
        tpot_ms = decode_ms / max(n_gen - 1, 1)
        tps = (n_gen / max(total_ms / 1000.0, 1e-4))
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

        rec = GenerationTelemetry(
            mode=mode,
            model_id=self.model_id,
            prompt_tokens=prompt_len,
            bucket_tokens=bucket,
            generated_tokens=len(generated_ids),
            ttft_ms=round(ttft_ms, 2),
            tpot_ms=round(tpot_ms, 2),
            total_ms=round(total_ms, 2),
            tokens_per_sec=round(tps, 2),
            compile_delta=compile_delta,
            total_compiles=after_compiles,
            output_text=text,
            backend_note=f"Live TPU ({self.topology.device_kind if self.topology else 'tpu'})",
        )
        self._history.append(rec)
        return rec

    def _generate_demo_offline(
        self,
        prompt: str,
        mode: str,
        max_new_tokens: int,
    ) -> GenerationTelemetry:
        """Offline UI preview mode (explicitly labeled as simulated, never real TPU metrics)."""
        prompt_tokens = max(4, len(prompt.split()))
        use_static = mode in ("compile_static", "compile_static_pallas")
        bucket = select_static_bucket(prompt_tokens, max_new_tokens) if use_static else prompt_tokens

        compile_delta = 0
        if mode == "compile_dynamic" and prompt_tokens not in self._demo_seen_lengths:
            self._demo_seen_lengths.add(prompt_tokens)
            compile_delta = 1
        elif use_static and bucket not in self._demo_seen_buckets:
            self._demo_seen_buckets.add(bucket)
            compile_delta = 1
        self._demo_total_compiles += compile_delta

        base_tps = {
            "eager": 18.5,
            "compile_dynamic": 34.0 if compile_delta == 0 else 7.2,
            "compile_static": 46.5 if compile_delta == 0 else 16.0,
            "compile_static_pallas": 51.0 if compile_delta == 0 else 17.5,
        }[mode]
        n_gen = min(max_new_tokens, 24)
        total_ms = (n_gen / base_tps) * 1000.0
        ttft_ms = total_ms * (0.65 if compile_delta > 0 else 0.18)
        tpot_ms = (total_ms - ttft_ms) / max(n_gen - 1, 1)

        rec = GenerationTelemetry(
            mode=mode,
            model_id=self.model_id,
            prompt_tokens=prompt_tokens,
            bucket_tokens=bucket,
            generated_tokens=n_gen,
            ttft_ms=round(ttft_ms, 2),
            tpot_ms=round(tpot_ms, 2),
            total_ms=round(total_ms, 2),
            tokens_per_sec=round(base_tps, 2),
            compile_delta=compile_delta,
            total_compiles=self._demo_total_compiles,
            output_text=(
                f"[OFFLINE DEMO PREVIEW — NOT REAL TPU EXECUTION]\n"
                f"Mode={mode} | Bucket={bucket} | Prompt='{prompt[:60]}'\n"
                f"Static 128-aligned bucketing avoids XLA recompiles once warmed."
            ),
            backend_note="Offline UI Demo (Simulated)",
        )
        self._history.append(rec)
        return rec

    def capture_xprof_summary(self, prompt: str = "Explain TPU systolic arrays briefly.") -> dict[str, Any]:
        """Capture a short live `.xplane.pb` trace on TPU or return a sample trace in demo mode."""
        if self.demo_offline:
            return parse_xspace_bytes(build_synthetic_xplane_bytes())

        self.ensure_loaded()
        prof_dir = self.trace_dir / f"trace_{int(time.time())}"
        prof_dir.mkdir(parents=True, exist_ok=True)
        prof_mod = getattr(getattr(torch, "tpu", None), "profiler", None)
        tpu_cfg_cls = getattr(prof_mod, "TpuProfilerConfig", None) if prof_mod is not None else None
        tpu_activity = getattr(torch.profiler.ProfilerActivity, "TPU", None)
        if tpu_cfg_cls is not None and tpu_activity is not None:
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, tpu_activity],
                experimental_config=tpu_cfg_cls(run_dir=str(prof_dir)),
            ):
                self.generate(prompt, mode="compile_static_pallas", max_new_tokens=8)
        else:
            with torch.profiler.profile(
                on_trace_ready=torch.profiler.tensorboard_trace_handler(str(prof_dir))
            ):
                self.generate(prompt, mode="compile_static_pallas", max_new_tokens=8)

        traces = sorted(prof_dir.rglob("*.xplane.pb*"))
        if not traces:
            raise RuntimeError(f"Profiler completed without writing .xplane.pb under {prof_dir}")
        return parse_xplane_file(traces[-1])

    @property
    def history(self) -> list[GenerationTelemetry]:
        return list(self._history)
