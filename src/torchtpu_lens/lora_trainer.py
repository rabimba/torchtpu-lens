"""2-Minute BF16 LoRA Fine-Tuning on Free Colab TPUs with Static Sequence Padding."""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Iterator
from typing import Any

import torch

from torchtpu_lens.env_hygiene import (
    snapshot_compile_counts,
    synchronize_device,
    total_compile_metric,
)
from torchtpu_lens.serving_engine import TPUServingEngine

DEFAULT_LORA_SAMPLES = [
    {"prompt": "Summarize in 1 line: TPU systolic arrays.", "response": "2D matrix units that reuse weights across systolic waves for dense matmuls."},
    {"prompt": "Summarize in 1 line: Why XLA recompiles.", "response": "Dynamic tensor shapes invalidate compiled HLO graphs and force re-tracing."},
    {"prompt": "Summarize in 1 line: Static bucketing.", "response": "Padding inputs to fixed 128-aligned lengths lets XLA compile once and reuse."},
    {"prompt": "Summarize in 1 line: Pallas jax_op.", "response": "A PyTorch bridge that invokes VMEM-tiled Pallas TPU kernels natively."},
    {"prompt": "Summarize in 1 line: Gemma 4 on Colab.", "response": "BFloat16 Gemma models run smoothly on free Colab TPUs with persistent caches."},
    {"prompt": "Summarize in 1 line: XProf xplane.pb.", "response": "OpenXLA's binary trace format recording device kernels and host syncs."},
    {"prompt": "Summarize in 1 line: Persistent XLA cache.", "response": "Disk-backed compiled executable storage that eliminates cold startup delays."},
    {"prompt": "Summarize in 1 line: BF16 LoRA.", "response": "Low-rank adapter tuning keeps base weights frozen so small TPUs fit training."},
]


@dataclasses.dataclass
class LoRAStepMetrics:
    """Telemetry emitted at each LoRA training step."""

    step: int
    loss: float
    step_ms: float
    compile_delta: int
    note: str


def parse_training_examples(custom_jsonl: str | None = None) -> list[dict[str, str]]:
    """Parse user-supplied JSONL pairs or return the built-in 8-example starter set."""
    if not custom_jsonl or not custom_jsonl.strip():
        return list(DEFAULT_LORA_SAMPLES)

    examples: list[dict[str, str]] = []
    for idx, line in enumerate(custom_jsonl.strip().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if "prompt" not in row or "response" not in row:
            raise ValueError(f"Line {idx} must contain 'prompt' and 'response' keys")
        examples.append({"prompt": str(row["prompt"]), "response": str(row["response"])})
    if not examples:
        raise ValueError("Custom JSONL contained zero training examples")
    return examples


class TPULoRATrainer:
    """Lightweight PEFT LoRA fine-tuner using static sequence padding to avoid XLA churn."""

    def __init__(self, engine: TPUServingEngine) -> None:
        self.engine = engine
        self.peft_model: Any = None
        self.loss_history: list[LoRAStepMetrics] = []

    def train_steps(
        self,
        num_steps: int = 12,
        learning_rate: float = 3e-4,
        max_seq_len: int = 128,
        lora_r: int = 8,
        custom_jsonl: str | None = None,
    ) -> Iterator[LoRAStepMetrics]:
        """Run a short BF16 LoRA training loop with fixed [B, max_seq_len] static shapes."""
        examples = parse_training_examples(custom_jsonl)
        self.loss_history.clear()

        if self.engine.demo_offline:
            for step in range(1, num_steps + 1):
                time.sleep(0.03)
                loss = 2.6 * (0.86 ** (step - 1)) + 0.25
                compile_delta = 1 if step == 1 else 0
                step_ms = 920.0 if step == 1 else 68.5
                rec = LoRAStepMetrics(
                    step=step,
                    loss=round(loss, 4),
                    step_ms=step_ms,
                    compile_delta=compile_delta,
                    note="Offline UI Demo (Simulated)",
                )
                self.loss_history.append(rec)
                yield rec
            return

        from peft import LoraConfig, TaskType, get_peft_model

        self.engine.ensure_loaded()
        base_model = self.engine.model
        tokenizer = self.engine.tokenizer

        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_r * 2,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
        )
        self.peft_model = get_peft_model(base_model, lora_cfg).to(self.engine.device)
        self.engine.invalidate_compiled_cache()
        self.peft_model.train()

        # Pre-tokenize and statically pad every example to [max_seq_len] -> zero recompiles
        formatted = [f"Prompt: {ex['prompt']}\nAnswer: {ex['response']}" for ex in examples]
        batch_enc = tokenizer(
            formatted,
            padding="max_length",
            truncation=True,
            max_length=max_seq_len,
            return_tensors="pt",
        )
        input_ids_all = batch_enc["input_ids"].to(self.engine.device)
        attn_all = batch_enc["attention_mask"].to(self.engine.device)
        labels_all = input_ids_all.clone()
        labels_all[attn_all == 0] = -100

        optimizer = torch.optim.AdamW(
            [p for p in self.peft_model.parameters() if p.requires_grad],
            lr=learning_rate,
        )
        compiled_step = torch.compile(self.peft_model.forward, backend="tpu")

        n_rows = input_ids_all.shape[0]
        batch_size = min(2, n_rows)

        for step in range(1, num_steps + 1):
            start_idx = ((step - 1) * batch_size) % n_rows
            indices = [(start_idx + offset) % n_rows for offset in range(batch_size)]
            idx_tensor = torch.tensor(indices, dtype=torch.long, device=self.engine.device)

            x_ids = input_ids_all.index_select(0, idx_tensor)
            x_mask = attn_all.index_select(0, idx_tensor)
            x_labels = labels_all.index_select(0, idx_tensor)

            before_c = total_compile_metric(snapshot_compile_counts())
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            out = compiled_step(input_ids=x_ids, attention_mask=x_mask, labels=x_labels)
            loss = out.loss
            loss.backward()
            optimizer.step()
            synchronize_device(self.engine.device)
            step_ms = (time.perf_counter() - t0) * 1000.0
            after_c = total_compile_metric(snapshot_compile_counts())

            rec = LoRAStepMetrics(
                step=step,
                loss=round(float(loss.detach().to("cpu").item()), 4),
                step_ms=round(step_ms, 2),
                compile_delta=max(0, after_c - before_c),
                note=f"Live TPU LoRA (static len={max_seq_len})",
            )
            self.loss_history.append(rec)
            yield rec

        self.peft_model.eval()

    def compare_before_after(self, prompt: str, max_new_tokens: int = 32) -> tuple[str, str]:
        """Return (base_output, lora_output) for qualitative comparison in Tab 2."""
        if self.engine.demo_offline:
            return (
                f"[OFFLINE PREVIEW BASE] {prompt} -> Generic unadapted response.",
                f"[OFFLINE PREVIEW LORA] {prompt} -> Concise TPU-adapted 1-line summary.",
            )

        if self.peft_model is None:
            base_res = self.engine.generate(prompt, mode="compile_static", max_new_tokens=max_new_tokens)
            return base_res.output_text, "(Run LoRA fine-tuning first to generate adapted output.)"

        self.peft_model.disable_adapter_layers()
        base_res = self.engine.generate(prompt, mode="compile_static", max_new_tokens=max_new_tokens)
        self.peft_model.enable_adapter_layers()
        lora_res = self.engine.generate(prompt, mode="compile_static", max_new_tokens=max_new_tokens)
        return base_res.output_text, lora_res.output_text
