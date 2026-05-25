#!/bin/bash
export PATH="/home/mycolay/.local/bin:/usr/bin:$PATH"

# Paths to the libraries we installed on python3.12
NP="/home/mycolay/.local/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$NP/nvidia/cuda_runtime/lib:$NP/nvidia/cublas/lib:$NP/nvidia/cuda_nvrtc/lib:$NP/nvidia/cufft/lib:$NP/nvidia/curand/lib:$NP/nvidia/cusolver/lib:$NP/nvidia/cusparse/lib:$NP/nvidia/nvjitlink/lib:$LD_LIBRARY_PATH"

python3.12 -u /mnt/c/ai_server/Si_моделювання/workspace/08_inna_melnyk_insilico/v2_high_quality_dft.py
