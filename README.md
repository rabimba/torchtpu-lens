# TorchTPU-Lens

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rabimba/torchtpu-lens/blob/main/notebooks/torchtpu_lens_colab.ipynb)
[**Technical Deep-Dive Blog Post**](https://blog.rabimba.fyi/2026/12/torchtpu-lens-serving-lora-fine-tuning.html)

**TorchTPU-Lens** is a lightweight, developer-focused interactive playground for **PyTorch on Google Cloud TPUs (`torch_tpu`)**—designed to run end-to-end on **free Google Colab TPUs** (`v2-8`, `v5e-1`, or `v6e-1`).

It turns four common TorchTPU developer questions into a visual 4-tab Gradio dashboard:
1. **Why is `torch.compile(backend="tpu")` recompiling every prompt?** Compare `Eager`, `Compile (Dynamic Shapes)`, and `Compile (Static 128-Buckets)` side by side on **Gemma 4** (`google/gemma-4-E2B-it` with automatic ungated fallback `Qwen/Qwen3-1.7B`) with live **Throughput** & **Cumulative XLA Recompiles** charts.
2. **Can I LoRA fine-tune Gemma 4 in 2 minutes on a free Colab TPU?** Run a live `bfloat16` PEFT LoRA loop with static sequence padding (`compile once, reuse forever`), watch the loss curve & compile-vs-cached latency bar chart, and compare **Base vs. LoRA** outputs.
3. **What is the TPU actually spending time on?** Capture a `.xplane.pb` trace via `torch.tpu.profiler` and inspect the op breakdown (`matmul_mxu`, `attention`, `pallas_jax_op`, `pad_or_layout`, `host_sync`) decoded in **pure Python with zero TensorFlow dependency**.
4. **How do I write a custom Pallas kernel inside PyTorch?** Explore `pallas_sampler.py`, a clean ~150-line `torch.tpu.pallas.jax_op` kernel implementing VMEM-tiled (`[128, 1024]`) fused temperature scaling + Gumbel-max sampling with **0 XLA recompiles** across varying temperatures.

---

## Live Screencasts (Captured on Free Colab TPU `v5e-1`)

| Tab | Demo | Observed Live Result |
| :--- | :--- | :--- |
| **1. Serving & Recompile Visualizer** | ![Tab 1](docs/media/tab1_serving_recompiles.gif) | `compile_static_pallas` (`Bucket: 128`): `6.3 tok/s`, `0` new compiles |
| **2. BF16 LoRA Fine-Tuner** | ![Tab 2](docs/media/tab2_lora_finetuner.gif) | `12/12` steps at `45.0 ms/step`, loss `5.69 -> 3.57`, `0` recompiles |
| **3. Zero-TF XProf Visual Inspector** | ![Tab 3](docs/media/tab3_xprof_inspector.gif) | `206.38 ms` decoded from `.xplane.pb` (`74.34 ms` MXU, `7.26 ms` Pallas) |
| **4. Pallas `jax_op` Sandbox** | ![Tab 4](docs/media/tab4_pallas_sandbox.gif) | `0.793 ms` on `(128, 4096)` tile, `Exact Parity: True` |

---

## Architecture

```mermaid
flowchart LR
    Dev["Developer CLI (colab-cli) or Browser"] -->|"Push & Open Notebook"| Colab["Free Google Colab TPU Runtime"]
    Colab -->|"BF16 Gemma 4 / Fallback"| Runner["Static-Bucket Serving & LoRA Trainer"]
    Runner -->|"Optional Custom Kernel"| Pallas["Pallas jax_op Sampler (128x1024 VMEM)"]
    Runner -->|"TpuProfilerConfig"| XPlane["Live .xplane.pb Trace"]
    XPlane -->|"Pure-Python Wire Parser"| Metrics["Op Breakdown & Host Syncs"]
    Runner -->|"Dynamo / Backend Counters"| Metrics
    Metrics -->|"Live Plots, Loss Curve & Chat"| UI["4-Tab Gradio Dashboard (Public URL)"]
```

---

## Quickstart

### Option 1: Free Google Colab TPU via `google-colab-cli` (Recommended)

Provision a live Colab TPU directly from your terminal using [`googlecolab/google-colab-cli`](https://github.com/googlecolab/google-colab-cli):

```bash
uv tool install google-colab-cli   # Note: use a Python build with sqlite3 (e.g. /usr/bin/python3.12)
colab whoami                       # One-time OAuth2 / ADC login check

# Provision a free Colab TPU, run full verification, download trace, and stop (or pass --launch-ui)
bash scripts/run_on_colab_tpu.sh --stop
```

Or open the interactive notebook directly in the browser via the badge above (**Runtime -> Change runtime type -> TPU**):

```bash
pip install git+https://github.com/rabimba/torchtpu-lens.git
torchtpu-lens doctor
torchtpu-lens ui --share
```

> **Gated Gemma 4 Weights**: Add `HF_TOKEN` to Colab Secrets (`userdata.get("HF_TOKEN")`) to load `google/gemma-4-E2B-it`. Without a token, `torchtpu-lens` automatically switches to ungated `Qwen/Qwen3-1.7B` so every tab works out of the box.

### Option 2: Local Host UI Preview & Tests (No TPU Required)

```bash
pip install -e ".[dev]"
pytest -v -m host_only tests/

# Launch offline UI preview (explicitly labeled as simulated)
torchtpu-lens ui --demo-offline
```

---

## Key TorchTPU Engineering Patterns Demonstrated

- **`torch.accelerator` Public API**: Uses `torch.accelerator.is_available()`, `device_count()`, and `synchronize()` instead of internal-only `torch.tpu` availability helpers.
- **Zero-Recompile `torch.tpu.pallas.jax_op` Bridge**: Imports `jax` at module scope under `from __future__ import annotations` (required by `jax_op`'s `eval_str=True` signature check) and passes runtime scalars (`temperature`, `valid_vocab_size`) via a fixed `[8] float32` tensor instead of Python floats.
- **Persistent Disk Compilation Caches**: Configures `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT`, `XLA_CACHE_DIR`, and `JAX_COMPILATION_CACHE_DIR`, and symlinks `/dev/shm/torch_tpu_cache` when `/dev/shm` is small.
- **TensorFlow-Free XProf Parsing**: `xprof_lite.py` decodes OpenXLA `.xplane.pb` / `.xplane.pb.gz` protobuf wire payloads directly in Python without pulling TensorFlow into your PyTorch TPU environment.

## License

Apache-2.0
