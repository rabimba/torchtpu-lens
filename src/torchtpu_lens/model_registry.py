"""Model resolution with Gemma 4 primary target and ungated fallback."""

from __future__ import annotations

import dataclasses
import os

PRIMARY_GEMMA4_MODEL = "google/gemma-4-E2B-it"
UNGATED_FALLBACK_MODEL = "Qwen/Qwen3-1.7B"


@dataclasses.dataclass(frozen=True)
class ResolvedModel:
    """Resolved HuggingFace model selection and fallback metadata."""

    requested_model: str
    active_model: str
    used_fallback: bool
    reason: str


def get_hf_token() -> str | None:
    """Return active HuggingFace token from environment or local cache if present."""
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    try:
        from huggingface_hub import HfFolder

        token = HfFolder.get_token()
        if token:
            return token
    except Exception:
        pass
    return None


def resolve_model_choice(
    requested_model: str = PRIMARY_GEMMA4_MODEL,
    fallback_model: str = UNGATED_FALLBACK_MODEL,
    check_hub: bool = False,
) -> ResolvedModel:
    """Resolve model ID, falling back to an ungated model if Gemma 4 lacks auth."""
    req = (requested_model or PRIMARY_GEMMA4_MODEL).strip()
    token = get_hf_token()

    is_gated_gemma = "gemma" in req.lower() and req.lower().startswith("google/")
    if is_gated_gemma and not token:
        return ResolvedModel(
            requested_model=req,
            active_model=fallback_model,
            used_fallback=True,
            reason=(
                f"No HF_TOKEN found for gated '{req}'. "
                f"Automatically switched to ungated fallback '{fallback_model}'."
            ),
        )

    if check_hub:
        try:
            from huggingface_hub import HfApi

            HfApi(token=token).model_info(req)
        except Exception as exc:
            if req != fallback_model:
                return ResolvedModel(
                    requested_model=req,
                    active_model=fallback_model,
                    used_fallback=True,
                    reason=f"Unable to access '{req}' ({exc}). Falling back to '{fallback_model}'.",
                )

    return ResolvedModel(
        requested_model=req,
        active_model=req,
        used_fallback=False,
        reason=f"Using requested model '{req}'.",
    )
