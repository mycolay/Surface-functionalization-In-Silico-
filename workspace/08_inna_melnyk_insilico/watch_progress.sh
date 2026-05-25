#!/bin/bash
# Live telemetry watcher for the DFT adsorption study.
# Runs the progress dashboard in a loop, clearing the screen every 10 seconds.

# Path to the directory
DIR="/mnt/c/ai_server/Si_моделювання/workspace/08_inna_melnyk_insilico"

# Add local bin to path
export PATH="/home/mycolay/.local/bin:/usr/bin:$PATH"

# Run watch if available, otherwise fallback to while loop
if command -v watch &> /dev/null; then
    watch -c -n 5 "$DIR/check_progress.py"
else
    while true; do
        clear
        "$DIR/check_progress.py"
        sleep 5
    done
fi
