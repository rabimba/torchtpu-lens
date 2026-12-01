"""Educational Pallas TPU Kernel via `torch.tpu.pallas.jax_op`: Fused Temperature + Gumbel-Max Sampler.

Demonstrates three practical TorchTPU kernel engineering patterns for developers:
1. `from __future__ import annotations` + module-level `import jax` so `jax_op`'s
   `inspect.signature(..., eval_str=True)` resolves type annotations cleanly.
2. Static TPU tile alignment (`128` rows x `1024` vocab columns) streamed through
   VMEM so `[B, V]` probability tensors are never materialized in HBM.
3. Passing runtime parameters (`temperature`, `valid_vocab_size`) inside a fixed-shape
   `[8] float32` tensor rather than Python scalars so XLA compiles once and achieves
   ZERO recompilations across varying sampling temperatures.
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

try:
    import jax
except ImportError:
    jax = None  # type: ignore[assignment]


TPU_ROW_TILE = 128
VOCAB_VMEM_TILE = 1024


def align_up(value: int, multiple: int) -> int:
    """Round positive integer `value` up to the nearest multiple of `multiple`."""
    if multiple <= 0:
        raise ValueError(f"multiple must be positive, got {multiple}")
    if value <= 0:
        return multiple
    return ((value + multiple - 1) // multiple) * multiple


@dataclasses.dataclass(frozen=True)
class FusedSampleOutputs:
    """Outputs of fused temperature-scaled sampling."""

    token_ids: torch.Tensor   # [B] int32
    max_scores: torch.Tensor  # [B] float32


def tiled_gumbel_sample_numpy(
    logits: np.ndarray,
    gumbel_noise: np.ndarray,
    temperature: float,
    valid_vocab_size: int,
    vocab_tile: int = VOCAB_VMEM_TILE,
) -> tuple[np.ndarray, np.ndarray]:
    """Host-verifiable NumPy reference mirroring the VMEM-tiled Pallas recurrence."""
    if logits.ndim != 2 or gumbel_noise.shape != logits.shape:
        raise ValueError("logits and gumbel_noise must share 2D shape [M, V_pad]")
    m_rows, v_pad = logits.shape
    if v_pad % vocab_tile != 0:
        raise ValueError(f"v_pad ({v_pad}) must be divisible by vocab_tile ({vocab_tile})")

    best_val = np.full((m_rows, 1), -np.inf, dtype=np.float32)
    best_idx = np.zeros((m_rows, 1), dtype=np.int32)
    inv_temp = np.float32(1.0 / max(temperature, 1e-5)) if temperature > 0.0 else np.float32(1.0)
    use_noise = temperature > 0.0

    for v_start in range(0, v_pad, vocab_tile):
        cols = np.arange(v_start, v_start + vocab_tile, dtype=np.int32)[None, :]
        valid = cols < valid_vocab_size
        tile = logits[:, v_start : v_start + vocab_tile].astype(np.float32)
        if use_noise:
            noise_tile = gumbel_noise[:, v_start : v_start + vocab_tile].astype(np.float32)
            scored = tile * inv_temp + noise_tile
        else:
            scored = tile
        masked = np.where(valid, scored, -1e30).astype(np.float32)
        tile_max = np.max(masked, axis=1, keepdims=True)
        tile_idx = np.argmax(masked, axis=1, keepdims=True).astype(np.int32) + v_start
        take = tile_max > best_val
        best_idx = np.where(take, tile_idx, best_idx)
        best_val = np.maximum(best_val, tile_max)

    return best_idx.squeeze(1).astype(np.int32), best_val.squeeze(1).astype(np.float32)


def pytorch_reference_sample(
    logits: torch.Tensor,
    gumbel_noise: torch.Tensor,
    control_params: torch.Tensor,
    valid_vocab_size: int | None = None,
) -> FusedSampleOutputs:
    """Pure PyTorch reference implementation runnable on CPU or TPU."""
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D [B, V] logits, got {tuple(logits.shape)}")
    v_valid = valid_vocab_size if valid_vocab_size is not None else logits.shape[1]
    logits_f32 = logits[:, :v_valid].to(torch.float32)
    noise_f32 = gumbel_noise[:, :v_valid].to(torch.float32)

    temperature = control_params[0].to(torch.float32)
    is_stochastic = (temperature > 0.0).to(torch.float32)
    safe_temp = torch.clamp(temperature, min=1e-5)
    scaled = logits_f32 * (is_stochastic / safe_temp + (1.0 - is_stochastic))
    scored = scaled + is_stochastic * noise_f32

    max_scores, token_ids = torch.max(scored, dim=-1)
    return FusedSampleOutputs(
        token_ids=token_ids.to(torch.int32),
        max_scores=max_scores.to(torch.float32),
    )


_CACHED_JAX_SAMPLER: Callable[..., Any] | None = None


def _get_jax_op_sampler() -> Callable[..., Any]:
    """Build and cache the static-tile Pallas fused sampler bound via `torch.tpu.pallas.jax_op`."""
    global _CACHED_JAX_SAMPLER
    if _CACHED_JAX_SAMPLER is not None:
        return _CACHED_JAX_SAMPLER

    import jax
    import jax.numpy as jnp
    import torch_tpu  # noqa: F401
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    pallas_bridge = getattr(getattr(torch, "tpu", None), "pallas", None)
    if pallas_bridge is None or not hasattr(pallas_bridge, "jax_op"):
        raise RuntimeError(
            "torch.tpu.pallas.jax_op is unavailable in this PyTorch environment. "
            "Install torch_tpu on a TPU runtime to execute Pallas kernels."
        )

    def _jax_fused_sample_fn(
        padded_logits: jax.Array,
        padded_noise: jax.Array,
        control_mat: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        m_pad, v_pad = padded_logits.shape
        num_m_tiles = m_pad // TPU_ROW_TILE
        num_v_tiles = v_pad // VOCAB_VMEM_TILE

        def _pallas_vmem_sampler_kernel(
            logits_ref: Any,
            noise_ref: Any,
            ctrl_ref: Any,
            out_idx_ref: Any,
            out_val_ref: Any,
            bval_scratch_ref: Any,
            bidx_scratch_ref: Any,
        ) -> None:
            v_idx = pl.program_id(1)
            v_start = v_idx * VOCAB_VMEM_TILE

            temperature = ctrl_ref[0, 0]
            valid_v = ctrl_ref[0, 1].astype(jnp.int32)
            is_stochastic = (temperature > 0.0).astype(jnp.float32)
            inv_temp = jnp.where(temperature > 0.0, 1.0 / jnp.maximum(temperature, 1e-5), 1.0)

            @pl.when(v_idx == 0)
            def _init_scratch() -> None:
                bval_scratch_ref[...] = jnp.full((TPU_ROW_TILE, 128), -jnp.inf, dtype=jnp.float32)
                bidx_scratch_ref[...] = jnp.zeros((TPU_ROW_TILE, 128), dtype=jnp.int32)

            tile_logits = logits_ref[...].astype(jnp.float32)
            tile_noise = noise_ref[...].astype(jnp.float32)
            col_ids = v_start + jnp.arange(VOCAB_VMEM_TILE, dtype=jnp.int32)[None, :]
            valid_cols = col_ids < valid_v

            scored = tile_logits * inv_temp + is_stochastic * tile_noise
            masked = jnp.where(valid_cols, scored, -1e30)

            tile_best_1d = jnp.max(masked, axis=1, keepdims=True)
            tile_idx_1d = jnp.min(
                jnp.where(masked == tile_best_1d, col_ids, v_start + VOCAB_VMEM_TILE),
                axis=1,
                keepdims=True,
            ).astype(jnp.int32)

            tile_best = jnp.broadcast_to(tile_best_1d, (TPU_ROW_TILE, 128))
            tile_idx = jnp.broadcast_to(tile_idx_1d, (TPU_ROW_TILE, 128))

            prev_val = bval_scratch_ref[...]
            prev_idx = bidx_scratch_ref[...]
            take = tile_best > prev_val
            bidx_scratch_ref[...] = jnp.where(take, tile_idx, prev_idx)
            bval_scratch_ref[...] = jnp.maximum(prev_val, tile_best)

            @pl.when(v_idx == num_v_tiles - 1)
            def _store_outputs() -> None:
                out_idx_ref[...] = bidx_scratch_ref[...]
                out_val_ref[...] = bval_scratch_ref[...]

        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((TPU_ROW_TILE, VOCAB_VMEM_TILE), lambda m_i, v_i: (m_i, v_i)),
                pl.BlockSpec((TPU_ROW_TILE, VOCAB_VMEM_TILE), lambda m_i, v_i: (m_i, v_i)),
                pl.BlockSpec((8, 128), lambda m_i, v_i: (0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((TPU_ROW_TILE, 128), lambda m_i, v_i: (m_i, 0)),
                pl.BlockSpec((TPU_ROW_TILE, 128), lambda m_i, v_i: (m_i, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((TPU_ROW_TILE, 128), jnp.float32),
                pltpu.VMEM((TPU_ROW_TILE, 128), jnp.int32),
            ],
            grid=(num_m_tiles, num_v_tiles),
        )

        idx_2d, val_2d = pl.pallas_call(
            _pallas_vmem_sampler_kernel,
            out_shape=(
                jax.ShapeDtypeStruct((m_pad, 128), jnp.int32),
                jax.ShapeDtypeStruct((m_pad, 128), jnp.float32),
            ),
            grid_spec=grid_spec,
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
        )(padded_logits, padded_noise, control_mat)

        return idx_2d[:, 0].astype(jnp.int32), val_2d[:, 0].astype(jnp.float32)

    jax_op_fn = pallas_bridge.jax_op
    params = list(inspect.signature(jax_op_fn).parameters.values())
    op_name = "torchtpu_lens::pallas_fused_sample"
    if len(params) >= 2 and params[0].name == "name" and params[1].name in ("fn", "op"):
        _CACHED_JAX_SAMPLER = jax_op_fn(op_name, _jax_fused_sample_fn)
    else:
        _CACHED_JAX_SAMPLER = jax_op_fn(name=op_name, fn=_jax_fused_sample_fn)
    return _CACHED_JAX_SAMPLER


def pallas_fused_sample(
    logits: torch.Tensor,
    gumbel_noise: torch.Tensor,
    control_params: torch.Tensor,
    valid_vocab_size: int | None = None,
) -> FusedSampleOutputs:
    """Execute static-tile Pallas fused sampler on `torch.device('tpu')`.

    Args:
        logits: [B, V] tensor on TPU.
        gumbel_noise: [B, V] standard Gumbel(0, 1) noise on TPU.
        control_params: [8] float32 tensor on TPU where control_params[0] = temperature.
        valid_vocab_size: Optional unpadded vocabulary size <= V.
    """
    if logits.device.type != "tpu":
        raise RuntimeError(
            f"pallas_fused_sample requires TPU tensors, got {logits.device}. "
            "Use pytorch_reference_sample for CPU execution."
        )
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D [B, V] logits, got {tuple(logits.shape)}")

    bsz, vocab_dim = logits.shape
    v_valid = valid_vocab_size if valid_vocab_size is not None else vocab_dim
    m_pad = align_up(bsz, TPU_ROW_TILE)
    v_pad = align_up(vocab_dim, VOCAB_VMEM_TILE)

    row_pad = m_pad - bsz
    col_pad = v_pad - vocab_dim
    if row_pad > 0 or col_pad > 0:
        padded_logits = torch.nn.functional.pad(logits, (0, col_pad, 0, row_pad), value=-1e30)
        padded_noise = torch.nn.functional.pad(gumbel_noise, (0, col_pad, 0, row_pad), value=0.0)
    else:
        padded_logits = logits
        padded_noise = gumbel_noise

    ctrl_flat = control_params.to(torch.float32).flatten()
    ctrl_vec = torch.zeros(128, dtype=torch.float32, device=logits.device)
    copy_n = min(ctrl_flat.numel(), 128)
    ctrl_vec[:copy_n] = ctrl_flat[:copy_n]
    ctrl_vec[1] = float(v_valid)
    ctrl_mat = ctrl_vec.unsqueeze(0).expand(8, 128).contiguous()

    custom_op = _get_jax_op_sampler()
    token_ids, max_scores = custom_op(padded_logits, padded_noise, ctrl_mat)
    return FusedSampleOutputs(
        token_ids=token_ids[:bsz],
        max_scores=max_scores[:bsz],
    )
