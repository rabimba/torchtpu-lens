"""Live Google Colab / Cloud TPU hardware tests for TorchTPU-Lens."""

from __future__ import annotations

import os

import pytest
import torch

from torchtpu_lens.env_hygiene import (
    ensure_persistent_cache_env,
    probe_tpu_topology,
    snapshot_compile_counts,
    synchronize_device,
    total_compile_metric,
)
from torchtpu_lens.pallas_sampler import pallas_fused_sample, pytorch_reference_sample

pytestmark = pytest.mark.tpu_required


def test_pallas_fused_sample_parity_and_zero_recompiles_on_tpu() -> None:
    ensure_persistent_cache_env()
    topo = probe_tpu_topology(strict=True)
    assert topo is not None

    device = torch.device("tpu")
    bsz = 8
    vocab = 4096
    torch.manual_seed(777)

    logits_tpu = (torch.randn((bsz, vocab), dtype=torch.float32) * 1.5).to(torch.bfloat16).to(device)
    noise_tpu = (
        -torch.log(-torch.log(torch.rand((bsz, vocab), dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6)))
    ).to(device)
    ctrl_tpu = torch.tensor([0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)

    ref_0 = pytorch_reference_sample(logits_tpu, noise_tpu, ctrl_tpu)
    pal_0 = pallas_fused_sample(logits_tpu, noise_tpu, ctrl_tpu)
    synchronize_device(device)
    assert torch.equal(pal_0.token_ids.to("cpu"), ref_0.token_ids.to("cpu"))

    before_compiles = total_compile_metric(snapshot_compile_counts())
    for step, temp in enumerate([0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 0.4, 0.0], start=1):
        ctrl_tpu.copy_(torch.tensor([temp, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device))
        ref = pytorch_reference_sample(logits_tpu, noise_tpu, ctrl_tpu)
        pal = pallas_fused_sample(logits_tpu, noise_tpu, ctrl_tpu)
        synchronize_device(device)
        assert torch.equal(pal.token_ids.to("cpu"), ref.token_ids.to("cpu")), f"Mismatch at step {step}"

    after_compiles = total_compile_metric(snapshot_compile_counts())
    assert after_compiles - before_compiles == 0


@pytest.mark.skipif(
    os.environ.get("TORCHTPU_LENS_RUN_E2E", "0") != "1",
    reason="Set TORCHTPU_LENS_RUN_E2E=1 to run full Gemma/Qwen3 serving, LoRA, and XProf E2E on TPU",
)
def test_end_to_end_serving_lora_and_xprof_on_tpu(tmp_path) -> None:
    from torchtpu_lens.lora_trainer import TPULoRATrainer
    from torchtpu_lens.serving_engine import TPUServingEngine

    engine = TPUServingEngine(demo_offline=False, trace_dir=tmp_path / "traces")
    r1 = engine.generate("Explain TPU systolic arrays briefly.", mode="compile_static_pallas", max_new_tokens=8)
    r2 = engine.generate("Explain static bucketing briefly.", mode="compile_static_pallas", max_new_tokens=8)
    assert r1.generated_tokens >= 1
    assert r2.compile_delta == 0

    trainer = TPULoRATrainer(engine)
    steps = list(trainer.train_steps(num_steps=3, max_seq_len=128))
    assert len(steps) == 3

    xprof = engine.capture_xprof_summary("What is VMEM?")
    assert xprof["plane_count"] >= 1
