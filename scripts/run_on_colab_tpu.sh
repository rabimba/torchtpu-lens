#!/usr/bin/env bash
# Provision a free Google Colab TPU runtime via `googlecolab/google-colab-cli`,
# upload `torchtpu-lens`, execute live TPU verification, download artifacts,
# and optionally launch the public Gradio UI or tear down the runtime.
#
# Usage:
#   bash scripts/run_on_colab_tpu.sh [--stop | --launch-ui] [--tpu v5e1]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION_NAME="${TORCHTPU_SESSION_NAME:-torchtpu-lens}"
TPU_CANDIDATES=("${TORCHTPU_TPU_TYPES:-v5e1 v6e1}")
MODE="verify-only"
EXPLICIT_TPU=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --launch-ui)
      MODE="launch-ui"
      shift
      ;;
    --stop)
      MODE="stop"
      shift
      ;;
    --tpu)
      EXPLICIT_TPU="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if ! command -v colab >/dev/null 2>&1; then
  echo "The official 'colab' CLI (google-colab-cli) is not installed."
  echo "Install it via: uv tool install --python /usr/bin/python3.12 google-colab-cli"
  exit 1
fi

echo "[1/5] Checking existing Colab sessions..."
colab sessions || true

if [[ -n "${EXPLICIT_TPU}" ]]; then
  TPU_LIST=("${EXPLICIT_TPU}")
else
  # shellcheck disable=SC2206
  TPU_LIST=(${TPU_CANDIDATES[*]})
fi

PROVISIONED=0
STATUS_OUT="$(colab status -s "${SESSION_NAME}" 2>&1 || true)"
if [[ "${STATUS_OUT}" == *"| Status:"* && "${STATUS_OUT}" != *"not found"* ]]; then
  echo "[2/5] Reusing existing active Colab session '${SESSION_NAME}'..."
  PROVISIONED=1
else
  for tpu_type in "${TPU_LIST[@]}"; do
    echo "[2/5] Attempting to provision Colab TPU session '${SESSION_NAME}' (--tpu ${tpu_type})..."
    if colab new --tpu "${tpu_type}" -s "${SESSION_NAME}"; then
      PROVISIONED=1
      echo "Provisioned Colab TPU '${tpu_type}' in session '${SESSION_NAME}'."
      break
    fi
    echo "TPU type '${tpu_type}' unavailable on current tier/capacity; trying next..."
  done
fi

if [[ "${PROVISIONED}" -ne 1 ]]; then
  echo "Could not allocate any Colab TPU (${TPU_LIST[*]})."
  echo "Check quota/usage via 'colab usage' or retry later."
  exit 1
fi

BUNDLE_TAR="/tmp/torchtpu_lens_bundle.tar.gz"
echo "[3/5] Packaging and uploading torchtpu-lens bundle..."
tar -czf "${BUNDLE_TAR}" -C "${REPO_ROOT}" pyproject.toml src tests scripts
colab upload -s "${SESSION_NAME}" "${BUNDLE_TAR}" /content/torchtpu_lens_bundle.tar.gz

echo "[4/5] Running live TPU verification on '${SESSION_NAME}'..."
EXEC_ENV_ARGS=()
if [[ -n "${HF_TOKEN:-}" ]]; then
  EXEC_ENV_ARGS+=(--env "HF_TOKEN=${HF_TOKEN}")
fi
if [[ -n "${TORCHTPU_LENS_MODEL:-}" ]]; then
  EXEC_ENV_ARGS+=(--env "TORCHTPU_LENS_MODEL=${TORCHTPU_LENS_MODEL}")
fi

colab exec -s "${SESSION_NAME}" --timeout 0 "${EXEC_ENV_ARGS[@]}" -f "${REPO_ROOT}/scripts/colab_remote_verify.py"

OUT_DIR="${REPO_ROOT}/colab_artifacts"
mkdir -p "${OUT_DIR}"
echo "[5/5] Downloading remote artifacts to ${OUT_DIR}..."
colab download -s "${SESSION_NAME}" /content/torchtpu_lens_artifacts/e2e_summary.json "${OUT_DIR}/e2e_summary.json" || true

TRACE_NAME="$(python3 -c "import json, pathlib; p = pathlib.Path('${OUT_DIR}/e2e_summary.json'); print(json.loads(p.read_text()).get('captured_trace_file', '')) if p.exists() else print('')")"
if [[ -n "${TRACE_NAME}" ]]; then
  colab download -s "${SESSION_NAME}" "/content/torchtpu_lens_artifacts/${TRACE_NAME}" "${OUT_DIR}/${TRACE_NAME}" || true
fi

if [[ "${MODE}" == "launch-ui" ]]; then
  echo "Launching public Gradio UI in-process on Colab TPU session '${SESSION_NAME}'..."
  colab exec -s "${SESSION_NAME}" --timeout 0 --env "PYTHONUNBUFFERED=1" "${EXEC_ENV_ARGS[@]}" <<'EOF'
import os, sys
sys.path.insert(0, "/content/torchtpu-lens/src")
from torchtpu_lens.app import build_gradio_app
from torchtpu_lens.model_registry import PRIMARY_GEMMA4_MODEL
demo = build_gradio_app(
    requested_model=os.environ.get("TORCHTPU_LENS_MODEL", PRIMARY_GEMMA4_MODEL),
    demo_offline=False,
)
demo.launch(server_name="0.0.0.0", server_port=7860, share=True, inline=False)
EOF
elif [[ "${MODE}" == "stop" ]]; then
  echo "Stopping Colab session '${SESSION_NAME}'..."
  colab stop -s "${SESSION_NAME}"
else
  echo "Verification finished. Session '${SESSION_NAME}' remains active; stop it with: colab stop -s ${SESSION_NAME}"
fi
