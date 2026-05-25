#!/bin/bash
VENV_PATH="/mnt/c/ai_server/Si_моделювання/workspace/wsl_env"
SITE_PACKAGES="$VENV_PATH/lib/python3.10/site-packages"
export LD_LIBRARY_PATH="$SITE_PACKAGES/nvidia/cublas/lib:$SITE_PACKAGES/nvidia/cuda_runtime/lib:$SITE_PACKAGES/nvidia/cudnn/lib:$SITE_PACKAGES/nvidia/cusolver/lib:$SITE_PACKAGES/nvidia/cusparse/lib:$SITE_PACKAGES/nvidia/cuda_nvrtc/lib:$SITE_PACKAGES/nvidia/nvjitlink/lib:$LD_LIBRARY_PATH"
export CUDA_PATH="/usr"
source "$VENV_PATH/bin/activate"
python -u /mnt/c/ai_server/Si_моделювання/workspace/08_inna_melnyk_insilico/08_ebhs_adsorption_study.py
