"""Interactive 4-Tab Gradio Visual Playground for TorchTPU-Lens."""

from __future__ import annotations

import json
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from torchtpu_lens.lora_trainer import DEFAULT_LORA_SAMPLES, LoRAStepMetrics, TPULoRATrainer
from torchtpu_lens.model_registry import PRIMARY_GEMMA4_MODEL
from torchtpu_lens.pallas_sampler import (
    align_up,
    pallas_fused_sample,
    pytorch_reference_sample,
)
from torchtpu_lens.serving_engine import SUPPORTED_MODES, GenerationTelemetry, TPUServingEngine


def render_serving_plot(history: list[GenerationTelemetry]) -> Any:
    """Render side-by-side Throughput (tok/s) and Cumulative XLA Recompiles chart."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    if not history:
        ax1.text(0.5, 0.5, "Run a prompt to see throughput", ha="center", va="center")
        ax2.text(0.5, 0.5, "Run prompts to track XLA recompiles", ha="center", va="center")
        ax1.axis("off")
        ax2.axis("off")
        fig.tight_layout()
        return fig

    turns = list(range(1, len(history) + 1))
    tps_vals = [h.tokens_per_sec for h in history]
    comp_vals = [h.total_compiles for h in history]
    colors = [
        "#64748b" if h.mode == "eager"
        else "#ef4444" if h.mode == "compile_dynamic"
        else "#2563eb" if h.mode == "compile_static"
        else "#10b981"
        for h in history
    ]

    ax1.bar(turns, tps_vals, color=colors)
    ax1.set_title("Generation Throughput (tok/s)")
    ax1.set_xlabel("Turn")
    ax1.set_ylabel("Tokens / sec")
    ax1.grid(axis="y", alpha=0.3)

    ax2.plot(turns, comp_vals, marker="o", linewidth=2.2, color="#dc2626")
    ax2.set_title("Cumulative XLA Compiles")
    ax2.set_xlabel("Turn")
    ax2.set_ylabel("Compiled Graphs")
    ax2.set_yticks(sorted(set(comp_vals + [0])))
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    return fig


def render_lora_plot(steps: list[LoRAStepMetrics]) -> Any:
    """Render live LoRA training loss and per-step latency chart."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    if not steps:
        ax1.text(0.5, 0.5, "Click Start LoRA Fine-Tune", ha="center", va="center")
        ax2.text(0.5, 0.5, "Step latency & cache warmup", ha="center", va="center")
        ax1.axis("off")
        ax2.axis("off")
        fig.tight_layout()
        return fig

    xs = [s.step for s in steps]
    losses = [s.loss for s in steps]
    latencies = [s.step_ms for s in steps]

    ax1.plot(xs, losses, marker="o", linewidth=2.0, color="#2563eb")
    ax1.set_title("BF16 LoRA Training Loss")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(alpha=0.3)

    bar_colors = ["#f59e0b" if s.compile_delta > 0 else "#10b981" for s in steps]
    ax2.bar(xs, latencies, color=bar_colors)
    ax2.set_title("Step Latency (Amber = Compile, Green = Cached)")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Step Time (ms)")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    return fig


def render_xprof_plot(summary: dict[str, Any]) -> Any:
    """Render TPU device operation time breakdown from `.xplane.pb` summary."""
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    breakdown = summary.get("device_op_breakdown_ms", {})
    if not breakdown or sum(breakdown.values()) <= 0:
        ax.text(0.5, 0.5, "No TPU device events found in trace", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        return fig

    labels = list(breakdown.keys())
    values = [breakdown[k] for k in labels]
    palette = ["#2563eb", "#0ea5e9", "#10b981", "#f59e0b", "#ef4444", "#64748b"]
    ax.barh(labels, values, color=palette[: len(labels)])
    ax.invert_yaxis()
    ax.set_xlabel("Device Time (ms)")
    ax.set_title(
        f"TPU Device Op Breakdown (Total={summary.get('total_device_ms', 0.0):.2f} ms | "
        f"Host Syncs={summary.get('host_sync_count', 0)})"
    )
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def build_gradio_app(
    requested_model: str = PRIMARY_GEMMA4_MODEL,
    demo_offline: bool = False,
) -> Any:
    """Build and return the 4-tab Gradio Blocks visual application."""
    import gradio as gr

    engine = TPUServingEngine(requested_model=requested_model, demo_offline=demo_offline)
    trainer = TPULoRATrainer(engine)

    topo = engine.topology
    topo_banner = (
        f"TPU Detected: **{topo.device_kind}** ({topo.chip_count} core(s), {topo.hbm_gb_per_chip} GiB/core, "
        f"provider=`{topo.backend_provider}`)"
        if topo is not None
        else "**Offline UI Demo Mode** (no TPU attached; pass live Colab TPU runtime for hardware execution)"
    )
    model_banner = f"Active Model: `{engine.model_id}` — {engine.resolved.reason}"
    default_jsonl = "\n".join(json.dumps(row) for row in DEFAULT_LORA_SAMPLES)

    with gr.Blocks(title="TorchTPU-Lens: Gemma 4 + Pallas + Visual XProf") as demo:
        gr.Markdown(
            f"# TorchTPU-Lens: Gemma 4 & Visual XProf Playground\n"
            f"{topo_banner}\n\n{model_banner}"
        )

        # ------------------------------------------------------------------
        # Tab 1: Serving & XLA Recompile Visualizer
        # ------------------------------------------------------------------
        with gr.Tab("1. Serving & Recompile Visualizer"):
            with gr.Row():
                prompt_box = gr.Textbox(
                    label="Prompt",
                    value="Explain in three short bullet points how TPU systolic arrays accelerate matrix multiplication.",
                    lines=3,
                )
            with gr.Row():
                mode_radio = gr.Radio(
                    choices=list(SUPPORTED_MODES),
                    value="compile_static_pallas",
                    label="Execution Mode",
                )
                max_tokens_slider = gr.Slider(8, 128, value=32, step=8, label="Max New Tokens")
                temp_slider = gr.Slider(0.0, 1.5, value=0.0, step=0.1, label="Temperature")
            run_btn = gr.Button("Generate & Record Telemetry", variant="primary")
            with gr.Row():
                output_text = gr.Textbox(label="Model Output", lines=5)
                metrics_md = gr.Markdown(label="Latest Turn Telemetry")
            serving_plot = gr.Plot(label="Throughput & XLA Recompile History")

            def on_generate(prompt: str, mode: str, max_new: int, temp: float) -> tuple[str, str, Any]:
                rec = engine.generate(prompt, mode=mode, max_new_tokens=int(max_new), temperature=float(temp))
                md = (
                    f"- **Backend**: {rec.backend_note}\n"
                    f"- **Mode**: `{rec.mode}` | **Prompt Tokens**: `{rec.prompt_tokens}` | "
                    f"**Bucket**: `{rec.bucket_tokens}`\n"
                    f"- **Throughput**: **{rec.tokens_per_sec} tok/s** | "
                    f"**TTFT**: `{rec.ttft_ms} ms` | **TPOT**: `{rec.tpot_ms} ms`\n"
                    f"- **New XLA Compiles This Turn**: `{rec.compile_delta}` "
                    f"(Total: `{rec.total_compiles}`)"
                )
                return rec.output_text, md, render_serving_plot(engine.history)

            run_btn.click(
                on_generate,
                inputs=[prompt_box, mode_radio, max_tokens_slider, temp_slider],
                outputs=[output_text, metrics_md, serving_plot],
            )

        # ------------------------------------------------------------------
        # Tab 2: 2-Minute BF16 LoRA Fine-Tuner
        # ------------------------------------------------------------------
        with gr.Tab("2. TPU LoRA Fine-Tuner"):
            gr.Markdown(
                "Fine-tune LoRA (`q_proj`, `v_proj`) in **bfloat16** using fixed `128`-token static padding "
                "so `torch.compile(backend='tpu')` compiles on Step 1 and reuses the cached graph afterward."
            )
            with gr.Row():
                lora_steps = gr.Slider(4, 30, value=12, step=2, label="Training Steps")
                lora_lr = gr.Number(value=3e-4, label="Learning Rate")
                lora_r = gr.Dropdown(choices=[4, 8, 16], value=8, label="LoRA Rank (r)")
            custom_data = gr.Textbox(label="Training JSONL (prompt + response)", value=default_jsonl, lines=6)
            train_btn = gr.Button("Start BF16 LoRA Fine-Tune", variant="primary")
            lora_status = gr.Markdown("Ready.")
            lora_plot = gr.Plot(label="Live LoRA Loss & Step Latency")

            with gr.Row():
                eval_prompt = gr.Textbox(
                    label="Test Prompt (Before vs. After LoRA)",
                    value="Summarize in 1 line: Static bucketing.",
                )
                compare_btn = gr.Button("Compare Base vs. LoRA")
            with gr.Row():
                base_out = gr.Textbox(label="Base Model Output", lines=3)
                lora_out = gr.Textbox(label="LoRA-Adapted Output", lines=3)

            def on_train(steps: int, lr: float, rank: int, jsonl: str) -> Any:
                collected: list[LoRAStepMetrics] = []
                for step_rec in trainer.train_steps(
                    num_steps=int(steps),
                    learning_rate=float(lr),
                    lora_r=int(rank),
                    custom_jsonl=jsonl,
                ):
                    collected.append(step_rec)
                    status = (
                        f"Step `{step_rec.step}/{int(steps)}` | Loss: **{step_rec.loss:.4f}** | "
                        f"Time: `{step_rec.step_ms:.1f} ms` | Compile Delta: `{step_rec.compile_delta}` | "
                        f"_{step_rec.note}_"
                    )
                    yield status, render_lora_plot(collected)

            train_btn.click(
                on_train,
                inputs=[lora_steps, lora_lr, lora_r, custom_data],
                outputs=[lora_status, lora_plot],
            )
            compare_btn.click(
                lambda p: trainer.compare_before_after(p),
                inputs=[eval_prompt],
                outputs=[base_out, lora_out],
            )

        # ------------------------------------------------------------------
        # Tab 3: Zero-TensorFlow XProf Visual Inspector
        # ------------------------------------------------------------------
        with gr.Tab("3. Visual XProf Inspector"):
            gr.Markdown(
                "Captures a live `.xplane.pb` trace via `torch.tpu.profiler` and decodes it in pure Python "
                "(zero TensorFlow / TensorBoard dependency)."
            )
            xprof_prompt = gr.Textbox(
                label="Trace Workload Prompt",
                value="Explain how VMEM tiling avoids HBM memory pressure.",
            )
            xprof_btn = gr.Button("Capture & Inspect .xplane.pb Trace", variant="primary")
            xprof_plot = gr.Plot(label="TPU Device Op Breakdown")
            xprof_json = gr.JSON(label="Decoded XSpace Telemetry Summary")

            def on_xprof(prompt: str) -> tuple[Any, dict[str, Any]]:
                summary = engine.capture_xprof_summary(prompt)
                return render_xprof_plot(summary), summary

            xprof_btn.click(on_xprof, inputs=[xprof_prompt], outputs=[xprof_plot, xprof_json])

        # ------------------------------------------------------------------
        # Tab 4: Pallas `jax_op` Sandbox
        # ------------------------------------------------------------------
        with gr.Tab("4. Pallas jax_op Sandbox"):
            gr.Markdown(
                "Test our ~120-line VMEM-tiled **Fused Temperature + Gumbel-Max Sampler** (`torch.tpu.pallas.jax_op`) "
                "against eager PyTorch. Changing `temperature` passes through a `[8] float32` control tensor—zero XLA recompiles."
            )
            with gr.Row():
                sb_batch = gr.Slider(1, 64, value=8, step=1, label="Batch Size (B)")
                sb_vocab = gr.Slider(1024, 32768, value=4096, step=1024, label="Vocab Size (V)")
                sb_temp = gr.Slider(0.0, 2.0, value=0.7, step=0.1, label="Temperature")
            sb_btn = gr.Button("Run Parity & Latency Check", variant="primary")
            sb_out = gr.Markdown("Click to run kernel check.")

            def on_pallas_sandbox(bsz: int, vocab: int, temp: float) -> str:
                torch.manual_seed(42)
                logits_cpu = torch.randn((int(bsz), int(vocab)), dtype=torch.float32)
                noise_cpu = -torch.log(
                    -torch.log(torch.rand((int(bsz), int(vocab)), dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6))
                )
                ctrl_cpu = torch.tensor([float(temp), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
                ref = pytorch_reference_sample(logits_cpu, noise_cpu, ctrl_cpu)

                if engine.demo_offline or engine.device.type != "tpu":
                    return (
                        f"- **Mode**: Host PyTorch Reference (attach TPU runtime to execute `torch.tpu.pallas.jax_op`)\n"
                        f"- **Padded Tile Shape**: `({align_up(int(bsz), 128)}, {align_up(int(vocab), 1024)})`\n"
                        f"- **Sampled Token IDs (first 8)**: `{ref.token_ids[:8].tolist()}`"
                    )

                logits_tpu = logits_cpu.to(torch.bfloat16).to(engine.device)
                noise_tpu = noise_cpu.to(engine.device)
                ctrl_tpu = ctrl_cpu.to(engine.device)

                t0 = time.perf_counter()
                pal = pallas_fused_sample(logits_tpu, noise_tpu, ctrl_tpu, valid_vocab_size=int(vocab))
                dt_ms = (time.perf_counter() - t0) * 1000.0
                matches = bool(torch.equal(pal.token_ids.to("cpu"), ref.token_ids))
                return (
                    f"- **Device**: `{engine.device}` | **Padded Tile**: `({align_up(int(bsz), 128)}, {align_up(int(vocab), 1024)})`\n"
                    f"- **Exact Parity vs PyTorch Eager**: `{matches}`\n"
                    f"- **Kernel Latency**: `{dt_ms:.3f} ms`\n"
                    f"- **Sampled Token IDs (first 8)**: `{pal.token_ids[:8].to('cpu').tolist()}`"
                )

            sb_btn.click(on_pallas_sandbox, inputs=[sb_batch, sb_vocab, sb_temp], outputs=[sb_out])

    return demo
