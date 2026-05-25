#!/usr/bin/env python3
"""
DFT Adsorption Study v2 — Live Progress Monitor Dashboard
=========================================================
Checks the real-time status of the high-quality DFT calculations
and prints a beautiful visual progress bar and estimated timeline.
"""

import os
import sys
import time

WORK = "/mnt/c/ai_server/Si_моделювання/workspace/08_inna_melnyk_insilico"
XYZ_V2 = f"{WORK}/xyz_v2"
LOG_FILE = f"{WORK}/v2_experiment.log"

def get_opt_step(label):
    log_path = f"{XYZ_V2}/{label}_opt.log"
    if not os.path.exists(log_path):
        return 0
    try:
        with open(log_path, "r") as f:
            lines = f.readlines()
        steps = []
        for line in lines:
            if "BFGS:" in line:
                parts = line.split()
                if len(parts) >= 2:
                    steps.append(int(parts[1]))
        return max(steps) if steps else 0
    except:
        return 0

def main():
    # 27 total discrete tasks in the V2 workflow
    tasks = [
        # Geometry Optimizations (8)
        ("opt_ebhs_a", "Optimization: EBHS-A cluster"),
        ("opt_ebhs_a_h", "Optimization: EBHS-A-H+ cluster"),
        ("opt_ebhs_t", "Optimization: EBHS-T cluster"),
        ("opt_cu_aqua", "Optimization: [Cu(H2O)6]2+"),
        ("opt_dye_cupc", "Optimization: CuPc-Dye2-"),
        ("opt_complex_cu_amine", "Optimization: Cu@Amine complex"),
        ("opt_complex_cu_thiol", "Optimization: Cu@Thiol complex"),
        ("opt_complex_dye", "Optimization: Dye@NH3+ complex"),
        # TZVP Single points (8)
        ("sp_ebhs_a", "def2-TZVP Single Point: EBHS-A"),
        ("sp_ebhs_a_h", "def2-TZVP Single Point: EBHS-A-H+"),
        ("sp_ebhs_t", "def2-TZVP Single Point: EBHS-T"),
        ("sp_cu_aqua", "def2-TZVP Single Point: [Cu(H2O)6]2+"),
        ("sp_dye_cupc", "def2-TZVP Single Point: CuPc-Dye2-"),
        ("sp_complex_cu_amine", "def2-TZVP Single Point: Cu@Amine"),
        ("sp_complex_cu_thiol", "def2-TZVP Single Point: Cu@Thiol"),
        ("sp_complex_dye", "def2-TZVP Single Point: Dye@NH3+"),
        # PCM Solvation (8)
        ("solv_ebhs_a", "IEF-PCM Solvation: EBHS-A"),
        ("solv_ebhs_a_h", "IEF-PCM Solvation: EBHS-A-H+"),
        ("solv_ebhs_t", "IEF-PCM Solvation: EBHS-T"),
        ("solv_cu_aqua", "IEF-PCM Solvation: [Cu(H2O)6]2+"),
        ("solv_dye_cupc", "IEF-PCM Solvation: CuPc-Dye2-"),
        ("solv_complex_cu_amine", "IEF-PCM Solvation: Cu@Amine"),
        ("solv_complex_cu_thiol", "IEF-PCM Solvation: Cu@Thiol"),
        ("solv_complex_dye", "IEF-PCM Solvation: Dye@NH3+"),
        # BSSE Counterpoise (3)
        ("bsse_complex_cu_amine", "BSSE Correction: Cu@Amine"),
        ("bsse_complex_cu_thiol", "BSSE Correction: Cu@Thiol"),
        ("bsse_complex_dye", "BSSE Correction: Dye@NH3+"),
    ]

    status = {}
    for tid, desc in tasks:
        status[tid] = "PENDING"

    # Analyze based on logs
    log_content = ""
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r") as f:
            log_content = f.read()

    # Process logs to determine states
    # 1. Optimizations
    opt_labels = ["ebhs_a", "ebhs_a_h", "ebhs_t", "cu_aqua", "dye_cupc", "complex_cu_amine", "complex_cu_thiol", "complex_dye"]
    active_opt = None
    for label in opt_labels:
        # Check if finished
        if os.path.exists(f"{XYZ_V2}/{label}_optimized.xyz"):
            status[f"opt_{label}"] = "COMPLETED"
        elif f"Optimizing {label}" in log_content:
            status[f"opt_{label}"] = "RUNNING"
            active_opt = label
            break

    # 2. Single points
    for label in opt_labels:
        if f"E(TZVP)" in log_content and f"TZVP SP for {label}" in log_content:
            status[f"sp_{label}"] = "COMPLETED"
        elif f"TZVP SP for {label}" in log_content:
            status[f"sp_{label}"] = "RUNNING"
            break

    # 3. Solvation
    for label in opt_labels:
        if f"Solvation for {label}..." in log_content:
            if "ΔE_solv =" in log_content.split(f"Solvation for {label}...")[1]:
                status[f"solv_{label}"] = "COMPLETED"
            else:
                status[f"solv_{label}"] = "RUNNING"
                break

    # 4. BSSE
    bsse_labels = ["complex_cu_amine", "complex_cu_thiol", "complex_dye"]
    for label in bsse_labels:
        if f"BSSE for {label}..." in log_content:
            if "BSSE =" in log_content.split(f"BSSE for {label}...")[1]:
                status[f"bsse_{label}"] = "COMPLETED"
            else:
                status[f"bsse_{label}"] = "RUNNING"
                break

    # Calculate percentages
    total = len(tasks)
    completed = sum(1 for tid, _ in tasks if status[tid] == "COMPLETED")
    running = sum(1 for tid, _ in tasks if status[tid] == "RUNNING")
    
    percent = (completed / total) * 100
    
    # Render dashboard
    print("=" * 80)
    print("  🔬 HIGH-QUALITY DFT ADSORPTION STUDY v2 — PROGRESS DASHBOARD")
    print("  GPU: NVIDIA RTX 3090  |  Method: B3LYP-D3(BJ)/def2-TZVP + PCM + BSSE")
    print("=" * 80)
    
    # Progress Bar
    bar_width = 40
    filled = int(bar_width * completed / total)
    bar = "█" * filled + "░" * (bar_width - filled)
    print(f"\n  Overall Progress: [{bar}] {completed}/{total} Tasks ({percent:.1f}%)")
    
    # Current action
    print("\n  Current Execution State:")
    found_running = False
    for tid, desc in tasks:
        if status[tid] == "RUNNING":
            step_info = ""
            if "opt_" in tid:
                label = tid.replace("opt_", "")
                curr_step = get_opt_step(label)
                step_info = f" (BFGS Step {curr_step})"
            print(f"    ▶ \033[93m[RUNNING]\033[0m {desc}{step_info}")
            found_running = True
            break
    if not found_running:
        if completed == total:
            print("    🎉 \033[92m[COMPLETED]\033[0m All calculations completed successfully!")
        else:
            print("    ⏳ \033[94m[INITIALIZING]\033[0m Waiting for scheduler or launching step...")

    # Tasks breakdown
    print("\n  Detailed Task Breakdown:")
    # 1. Optimizations
    print(f"    1. Geometry Optimizations (fmax=0.05, GPU):")
    for label in opt_labels:
        state = status[f"opt_{label}"]
        color = "\033[92m" if state == "COMPLETED" else ("\033[93m" if state == "RUNNING" else "\033[90m")
        step_info = f" (Step {get_opt_step(label)})" if state == "RUNNING" else ""
        print(f"       {color}[{state:<9}]{color} {label}{step_info}\033[0m")
        
    # 2. High-level SP
    completed_sp = sum(1 for l in opt_labels if status[f"sp_{l}"] == "COMPLETED")
    print(f"    2. def2-TZVP Single Points (GPU):            [{completed_sp}/8 completed]")
    
    # 3. Solvation
    completed_solv = sum(1 for l in opt_labels if status[f"solv_{l}"] == "COMPLETED")
    print(f"    3. IEF-PCM Water Solvation (def2-TZVP, CPU): [{completed_solv}/8 completed]")
    
    # 4. BSSE
    completed_bsse = sum(1 for l in bsse_labels if status[f"bsse_{l}"] == "COMPLETED")
    print(f"    4. Boys-Bernardi Counterpoise BSSE (CPU):    [{completed_bsse}/3 completed]")

    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()
