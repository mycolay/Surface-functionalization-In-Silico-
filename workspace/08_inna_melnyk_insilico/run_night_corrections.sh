#!/bin/bash
# ================================================================
# NIGHT CORRECTIONS LAUNCHER — B3LYP-D3BJ/def2-TZVP + SMD + BSSE
# Approved for fully autonomous overnight run until 08:00
# ================================================================

set -e

WORKSPACE="/mnt/c/ai_server/Si_моделювання"
INSILICO="${WORKSPACE}/workspace/08_inna_melnyk_insilico"
LOG="${INSILICO}/night_corrections.log"
ENV="${WORKSPACE}/workspace/wsl_env"

echo "=====================================================" | tee -a "$LOG"
echo "  START: $(date)" | tee -a "$LOG"
echo "=====================================================" | tee -a "$LOG"

# ─── Activate virtualenv ──────────────────────────────────────────
source "${ENV}/bin/activate"
echo "✓ Virtualenv: $(python --version)" | tee -a "$LOG"

# ─── GPU / CUDA Library Paths ─────────────────────────────────────
SITE_PKGS=$(python -c "import site; print(site.getsitepackages()[0])")
NVIDIA_LIBS="${SITE_PKGS}/nvidia"

for lib_dir in "${NVIDIA_LIBS}"/*/lib; do
    if [ -d "$lib_dir" ]; then
        export LD_LIBRARY_PATH="${lib_dir}:${LD_LIBRARY_PATH:-}"
    fi
done
# Explicit critical libs
export LD_LIBRARY_PATH="${NVIDIA_LIBS}/cuda_runtime/lib:${NVIDIA_LIBS}/cublas/lib:${NVIDIA_LIBS}/cusolver/lib:${NVIDIA_LIBS}/cufft/lib:${LD_LIBRARY_PATH:-}"

echo "✓ CUDA LD_LIBRARY_PATH set" | tee -a "$LOG"

# Test GPU
python -c "import cupy; cupy.cuda.Device(0).compute_capability; print('GPU OK:', cupy.cuda.runtime.getDeviceProperties(0)['name'])" | tee -a "$LOG" || echo "  Warning: GPU test failed" | tee -a "$LOG"

# ─── Try to install dftd3 for D3BJ dispersion ─────────────────────
echo "Attempting to install dftd3..." | tee -a "$LOG"
pip install dftd3 -q && echo "✓ dftd3 installed" | tee -a "$LOG" || \
pip install simple-dftd3 -q && echo "✓ simple-dftd3 installed" | tee -a "$LOG" || \
echo "  dftd3 not available — dispersion will be skipped" | tee -a "$LOG"

# ─── Run the main corrections script ─────────────────────────────
echo "" | tee -a "$LOG"
echo "Launching night_sp_corrections.py..." | tee -a "$LOG"
echo "" | tee -a "$LOG"

python -u "${INSILICO}/night_sp_corrections.py" 2>&1 | tee -a "$LOG"

EXIT_CODE=${PIPESTATUS[0]}

# ─── Completion report ───────────────────────────────────────────
echo "" | tee -a "$LOG"
echo "=====================================================" | tee -a "$LOG"
echo "  FINISHED: $(date)  (exit code: $EXIT_CODE)" | tee -a "$LOG"
echo "=====================================================" | tee -a "$LOG"

# Check if PDF exists and is recent
PDF="${WORKSPACE}/стаття/BifNS_article.pdf"
if [ -f "$PDF" ]; then
    SIZE=$(du -h "$PDF" | cut -f1)
    echo "✅ BifNS_article.pdf exists ($SIZE)" | tee -a "$LOG"
else
    echo "❌ PDF not found — check log" | tee -a "$LOG"
fi

deactivate
