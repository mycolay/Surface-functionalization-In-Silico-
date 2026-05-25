#!/bin/bash
# ================================================================
# LAUNCHER FOR FULL DFT CORRECTIONS — Autonomous & Corrected
# ================================================================

set -e

WORKSPACE="/mnt/c/ai_server/Si_моделювання"
INSILICO="${WORKSPACE}/workspace/08_inna_melnyk_insilico"
LOG="${INSILICO}/night_corrections.log"
ENV="${WORKSPACE}/workspace/wsl_env"

echo "=====================================================" | tee -a "$LOG"
echo "  START LAUNCHER: $(date)" | tee -a "$LOG"
echo "=====================================================" | tee -a "$LOG"

# ─── Activate virtualenv ──────────────────────────────────────────
source "${ENV}/bin/activate"
echo "✓ Virtualenv: $(python --version)" | tee -a "$LOG"

# ─── CUDA Paths ───────────────────────────────────────────────────
SITE_PKGS=$(python -c "import site; print(site.getsitepackages()[0])")
NVIDIA_LIBS="${SITE_PKGS}/nvidia"

export LD_LIBRARY_PATH="${NVIDIA_LIBS}/cuda_runtime/lib:${NVIDIA_LIBS}/cublas/lib:${NVIDIA_LIBS}/cusolver/lib:${NVIDIA_LIBS}/cufft/lib:${LD_LIBRARY_PATH:-}"

echo "✓ CUDA LD_LIBRARY_PATH configured" | tee -a "$LOG"

# ─── Run Python script ───────────────────────────────────────────
python3 -u "${INSILICO}/run_full_corrections.py" 2>&1 | tee -a "$LOG"

EXIT_CODE=${PIPESTATUS[0]}

echo "=====================================================" | tee -a "$LOG"
echo "  FINISHED LAUNCHER: $(date)  (exit code: $EXIT_CODE)" | tee -a "$LOG"
echo "=====================================================" | tee -a "$LOG"

deactivate
