"""Deterministic host-only tests for TorchTPU-Lens (no TPU hardware required)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import nbformat
import numpy as np
import pytest
import torch

from torchtpu_lens.cli import main as cli_main
from torchtpu_lens.env_hygiene import ensure_persistent_cache_env
from torchtpu_lens.lora_trainer import TPULoRATrainer, parse_training_examples
from torchtpu_lens.model_registry import (
    PRIMARY_GEMMA4_MODEL,
    UNGATED_FALLBACK_MODEL,
    resolve_model_choice,
)
from torchtpu_lens.pallas_sampler import (
    align_up,
    pallas_fused_sample,
    pytorch_reference_sample,
    tiled_gumbel_sample_numpy,
)
from torchtpu_lens.serving_engine import TPUServingEngine, select_static_bucket
from torchtpu_lens.xprof_lite import (
    build_synthetic_xplane_bytes,
    parse_xplane_file,
    parse_xspace_bytes,
)

pytestmark = pytest.mark.host_only

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("temperature", [0.0, 0.7, 1.3])
@pytest.mark.parametrize("valid_vocab", [1500, 2048, 3100])
def test_pallas_sampler_numpy_matches_pytorch_reference(
    temperature: float,
    valid_vocab: int,
) -> None:
    torch.manual_seed(123 + valid_vocab)
    bsz = 6
    v_pad = align_up(valid_vocab, 1024)
    logits = torch.randn((bsz, v_pad), dtype=torch.float32) * 2.0
    noise = -torch.log(
        -torch.log(torch.rand((bsz, v_pad), dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6))
    )
    ctrl = torch.tensor([temperature, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)

    ref = pytorch_reference_sample(logits, noise, ctrl, valid_vocab_size=valid_vocab)
    np_idx, np_vals = tiled_gumbel_sample_numpy(
        logits.numpy(),
        noise.numpy(),
        temperature=temperature,
        valid_vocab_size=valid_vocab,
    )

    np.testing.assert_array_equal(ref.token_ids.numpy(), np_idx)
    np.testing.assert_allclose(ref.max_scores.numpy(), np_vals, rtol=1e-5, atol=1e-5)


def test_pallas_sampler_rejects_cpu_tensors() -> None:
    logits = torch.randn((4, 1024), dtype=torch.float32)
    noise = torch.zeros_like(logits)
    ctrl = torch.zeros(8, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="requires TPU tensors"):
        pallas_fused_sample(logits, noise, ctrl)


def test_xprof_lite_decodes_raw_and_gzipped_xplane(tmp_path: Path) -> None:
    payload = build_synthetic_xplane_bytes()
    parsed = parse_xspace_bytes(payload)
    assert parsed["plane_count"] == 2
    assert parsed["device_planes"] == ["/device:TPU:0"]
    assert parsed["host_sync_count"] == 1
    assert parsed["device_op_breakdown_ms"]["matmul_mxu"] == pytest.approx(4.2, abs=1e-3)
    assert parsed["device_op_breakdown_ms"]["attention"] == pytest.approx(2.6, abs=1e-3)
    assert parsed["device_op_breakdown_ms"]["pallas_jax_op"] == pytest.approx(0.42, abs=1e-3)
    assert parsed["device_op_breakdown_ms"]["pad_or_layout"] == pytest.approx(0.55, abs=1e-3)

    pb_path = tmp_path / "sample.xplane.pb"
    pb_path.write_bytes(payload)
    assert parse_xplane_file(pb_path)["total_device_ms"] == parsed["total_device_ms"]

    gz_path = tmp_path / "sample.xplane.pb.gz"
    gz_path.write_bytes(gzip.compress(payload))
    assert parse_xplane_file(gz_path)["total_device_ms"] == parsed["total_device_ms"]


def test_model_registry_fallback_and_token_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("torchtpu_lens.model_registry.get_hf_token", lambda: None)

    res_no_tok = resolve_model_choice(PRIMARY_GEMMA4_MODEL, check_hub=False)
    assert res_no_tok.used_fallback is True
    assert res_no_tok.active_model == UNGATED_FALLBACK_MODEL

    monkeypatch.setattr("torchtpu_lens.model_registry.get_hf_token", lambda: "hf_dummy_token")
    res_with_tok = resolve_model_choice(PRIMARY_GEMMA4_MODEL, check_hub=False)
    assert res_with_tok.used_fallback is False
    assert res_with_tok.active_model == PRIMARY_GEMMA4_MODEL


def test_static_bucket_alignment_and_cache_env(tmp_path: Path) -> None:
    env = ensure_persistent_cache_env(tmp_path / "tpu_cache")
    assert Path(env["XLA_CACHE_DIR"]).is_dir()
    assert Path(env["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"]).is_dir()
    assert select_static_bucket(20, 32) == 128
    assert select_static_bucket(120, 32) == 256
    assert select_static_bucket(600, 64) == 768 or select_static_bucket(600, 64) == 1024


def test_offline_demo_serving_lora_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    engine = TPUServingEngine(demo_offline=True, trace_dir=tmp_path / "traces")
    r1 = engine.generate("short prompt", mode="compile_static_pallas", max_new_tokens=16)
    r2 = engine.generate("a slightly longer prompt here", mode="compile_static_pallas", max_new_tokens=16)
    assert r1.bucket_tokens == 128
    assert r2.bucket_tokens == 128
    assert r1.compile_delta == 1
    assert r2.compile_delta == 0

    trainer = TPULoRATrainer(engine)
    steps = list(trainer.train_steps(num_steps=4))
    assert len(steps) == 4
    assert steps[-1].loss < steps[0].loss
    base_txt, lora_txt = trainer.compare_before_after("Summarize TPU")
    assert "BASE" in base_txt and "LORA" in lora_txt

    xplane_path = tmp_path / "cli_test.xplane.pb.gz"
    xplane_path.write_bytes(gzip.compress(build_synthetic_xplane_bytes()))
    assert cli_main(["profile", "--file", str(xplane_path)]) == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["plane_count"] == 2

    assert cli_main(["doctor"]) == 0
    doc_out = json.loads(capsys.readouterr().out)
    assert "model_resolution" in doc_out


def test_parse_training_examples_validates_jsonl() -> None:
    rows = parse_training_examples('{"prompt": "hi", "response": "hello"}\n')
    assert rows == [{"prompt": "hi", "response": "hello"}]
    with pytest.raises(ValueError, match="prompt"):
        parse_training_examples('{"prompt": "only prompt"}')


def test_colab_notebook_valid_schema_and_tpu_metadata() -> None:
    nb_path = REPO_ROOT / "notebooks" / "torchtpu_lens_colab.ipynb"
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    assert nb.metadata.get("accelerator") == "TPU"
    assert len(nb.cells) >= 4


def test_matplotlib_plot_renderers_produce_figures() -> None:
    from torchtpu_lens.app import render_lora_plot, render_serving_plot, render_xprof_plot

    engine = TPUServingEngine(demo_offline=True)
    engine.generate("hello tpu", mode="compile_dynamic", max_new_tokens=16)
    engine.generate("hello tpu", mode="compile_static_pallas", max_new_tokens=16)
    fig1 = render_serving_plot(engine.history)
    assert len(fig1.axes) == 2

    trainer = TPULoRATrainer(engine)
    steps = list(trainer.train_steps(num_steps=4))
    fig2 = render_lora_plot(steps)
    assert len(fig2.axes) == 2

    fig3 = render_xprof_plot(parse_xspace_bytes(build_synthetic_xplane_bytes()))
    assert len(fig3.axes) == 1


def test_gradio_ui_builds_cleanly_in_offline_mode() -> None:
    pytest.importorskip("gradio")
    from torchtpu_lens.app import build_gradio_app

    demo = build_gradio_app(demo_offline=True)
    assert demo is not None


def test_ip_firewall_no_research_terms_leaked() -> None:
    forbidden = ("fp8blockdiff", "dflash", "dspark", "eagle3", "ebs-spec", "pallas-ebs", "tpu7x")
    for folder in ("src", "notebooks", "scripts"):
        for path in (REPO_ROOT / folder).rglob("*"):
            if path.is_file() and path.suffix in (".py", ".ipynb", ".sh", ".md"):
                content = path.read_text(encoding="utf-8").lower()
                for term in forbidden:
                    assert term not in content, f"Forbidden research term '{term}' found in {path}"
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8").lower()
    for term in forbidden:
        assert term not in readme_text, f"Forbidden research term '{term}' found in README.md"
