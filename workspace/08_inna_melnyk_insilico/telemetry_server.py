#!/usr/bin/env python3
"""
DFT Adsorption Study v2 — Live Telemetry Web Server
==================================================
A lightweight local web server that parses quantum-chemical optimization logs 
and provides a JSON API for a stunning, real-time web dashboard.
Uses ONLY Python standard library (no external dependencies).
"""

import os
import sys
import json
import http.server
import socketserver
import traceback

PORT = 5005
WORK = "/mnt/c/ai_server/Si_моделювання/workspace/08_inna_melnyk_insilico"
XYZ_V2 = f"{WORK}/xyz_v2"
LOG_FILE = f"{WORK}/v2_experiment.log"

def get_opt_history(label):
    log_path = f"{XYZ_V2}/{label}_opt.log"
    if not os.path.exists(log_path):
        return []
    history = []
    try:
        with open(log_path, "r") as f:
            for line in f:
                if "BFGS:" in line:
                    parts = line.split()
                    if len(parts) >= 5:
                        # Format: BFGS:   0 11:29:55   -58980.957378       31.559574
                        history.append({
                            "step": int(parts[1]),
                            "time": parts[2],
                            "energy": float(parts[3]),
                            "fmax": float(parts[4])
                        })
    except Exception as e:
        pass
    return history

def get_status_data():
    tasks = [
        # Geometry Optimizations (8)
        ("opt_ebhs_a", "Optimization: EBHS-A cluster", "opt"),
        ("opt_ebhs_a_h", "Optimization: EBHS-A-H+ cluster", "opt"),
        ("opt_ebhs_t", "Optimization: EBHS-T cluster", "opt"),
        ("opt_cu_aqua", "Optimization: [Cu(H2O)6]2+", "opt"),
        ("opt_dye_cupc", "Optimization: CuPc-Dye2-", "opt"),
        ("opt_complex_cu_amine", "Optimization: Cu@Amine complex", "opt"),
        ("opt_complex_cu_thiol", "Optimization: Cu@Thiol complex", "opt"),
        ("opt_complex_dye", "Optimization: Dye@NH3+ complex", "opt"),
        # TZVP Single points (8)
        ("sp_ebhs_a", "def2-TZVP Single Point: EBHS-A", "sp"),
        ("sp_ebhs_a_h", "def2-TZVP Single Point: EBHS-A-H+", "sp"),
        ("sp_ebhs_t", "def2-TZVP Single Point: EBHS-T", "sp"),
        ("sp_cu_aqua", "def2-TZVP Single Point: [Cu(H2O)6]2+", "sp"),
        ("sp_dye_cupc", "def2-TZVP Single Point: CuPc-Dye2-", "sp"),
        ("sp_complex_cu_amine", "def2-TZVP Single Point: Cu@Amine", "sp"),
        ("sp_complex_cu_thiol", "def2-TZVP Single Point: Cu@Thiol", "sp"),
        ("sp_complex_dye", "def2-TZVP Single Point: Dye@NH3+", "sp"),
        # PCM Solvation (8)
        ("solv_ebhs_a", "IEF-PCM Solvation: EBHS-A", "solv"),
        ("solv_ebhs_a_h", "IEF-PCM Solvation: EBHS-A-H+", "solv"),
        ("solv_ebhs_t", "IEF-PCM Solvation: EBHS-T", "solv"),
        ("solv_cu_aqua", "IEF-PCM Solvation: [Cu(H2O)6]2+", "solv"),
        ("solv_dye_cupc", "IEF-PCM Solvation: CuPc-Dye2-", "solv"),
        ("solv_complex_cu_amine", "IEF-PCM Solvation: Cu@Amine", "solv"),
        ("solv_complex_cu_thiol", "IEF-PCM Solvation: Cu@Thiol", "solv"),
        ("solv_complex_dye", "IEF-PCM Solvation: Dye@NH3+", "solv"),
        # BSSE Counterpoise (3)
        ("bsse_complex_cu_amine", "BSSE Correction: Cu@Amine", "bsse"),
        ("bsse_complex_cu_thiol", "BSSE Correction: Cu@Thiol", "bsse"),
        ("bsse_complex_dye", "BSSE Correction: Dye@NH3+", "bsse"),
    ]

    status = {tid: "PENDING" for tid, _, _ in tasks}
    log_content = ""
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, "r") as f:
                log_content = f.read()
        except:
            pass

    # Detect active states
    opt_labels = ["ebhs_a", "ebhs_a_h", "ebhs_t", "cu_aqua", "dye_cupc", "complex_cu_amine", "complex_cu_thiol", "complex_dye"]
    active_opt = None
    for label in opt_labels:
        if os.path.exists(f"{XYZ_V2}/{label}_optimized.xyz"):
            status[f"opt_{label}"] = "COMPLETED"
        elif f"Optimizing {label}" in log_content:
            status[f"opt_{label}"] = "RUNNING"
            active_opt = label
            break

    for label in opt_labels:
        if f"E(TZVP)" in log_content and f"TZVP SP for {label}" in log_content:
            status[f"sp_{label}"] = "COMPLETED"
        elif f"TZVP SP for {label}" in log_content:
            status[f"sp_{label}"] = "RUNNING"
            break

    for label in opt_labels:
        if f"Solvation for {label}..." in log_content:
            if "ΔE_solv =" in log_content.split(f"Solvation for {label}...")[1]:
                status[f"solv_{label}"] = "COMPLETED"
            else:
                status[f"solv_{label}"] = "RUNNING"
                break

    bsse_labels = ["complex_cu_amine", "complex_cu_thiol", "complex_dye"]
    for label in bsse_labels:
        if f"BSSE for {label}..." in log_content:
            if "BSSE =" in log_content.split(f"BSSE for {label}...")[1]:
                status[f"bsse_{label}"] = "COMPLETED"
            else:
                status[f"bsse_{label}"] = "RUNNING"
                break

    # Calculations
    total = len(tasks)
    completed = sum(1 for tid, _, _ in tasks if status[tid] == "COMPLETED")
    running = sum(1 for tid, _, _ in tasks if status[tid] == "RUNNING")
    percent = (completed / total) * 100

    # Build response
    current_task = None
    current_desc = "Initializing..."
    for tid, desc, _ in tasks:
        if status[tid] == "RUNNING":
            current_task = tid
            current_desc = desc
            break
    if not current_task and completed == total:
        current_desc = "All calculations completed successfully!"

    active_history = []
    if active_opt:
        active_history = get_opt_history(active_opt)

    detailed_opts = []
    for label in opt_labels:
        hist = get_opt_history(label)
        curr_step = len(hist) - 1 if hist else 0
        curr_energy = hist[-1]["energy"] if hist else None
        curr_fmax = hist[-1]["fmax"] if hist else None
        detailed_opts.append({
            "label": label,
            "status": status[f"opt_{label}"],
            "step": max(0, curr_step),
            "energy": curr_energy,
            "fmax": curr_fmax
        })

    return {
        "timestamp": time.time(),
        "total_tasks": total,
        "completed_tasks": completed,
        "running_tasks": running,
        "percent": round(percent, 1),
        "current_task": current_task,
        "current_desc": current_desc,
        "active_opt": active_opt,
        "active_history": active_history,
        "optimizations": detailed_opts,
        "single_points": {l: status[f"sp_{l}"] for l in opt_labels},
        "solvations": {l: status[f"solv_{l}"] for l in opt_labels},
        "bsse": {l: status[f"bsse_{l}"] for l in bsse_labels}
    }

class TelemetryHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/status":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            try:
                data = get_status_data()
                self.wfile.write(json.dumps(data).encode("utf-8"))
            except Exception as e:
                err = {"error": str(e), "trace": traceback.format_exc()}
                self.wfile.write(json.dumps(err).encode("utf-8"))
        elif self.path == "/" or self.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            html_path = f"{WORK}/index.html"
            if os.path.exists(html_path):
                with open(html_path, "rb") as f:
                    self.wfile.write(f.read())
            else:
                self.wfile.write(b"<h1>index.html not found!</h1>")
        else:
            # Default fallback
            super().do_GET()

def main():
    # Make sure we serve from the WORK directory
    os.chdir(WORK)
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("", PORT), TelemetryHandler) as httpd:
        print(f"📡 Telemetry Web Server running at http://localhost:{PORT}")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down telemetry server.")
            sys.exit(0)

if __name__ == "__main__":
    main()
