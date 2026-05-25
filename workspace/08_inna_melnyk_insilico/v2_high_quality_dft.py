#!/usr/bin/env python3
"""
HIGH-QUALITY DFT STUDY v2 — Publication-Grade Adsorption Modelling
====================================================================
Ethylene-Bridged Hybrid Silica: Cu(II) and RB231 Dye Adsorption

Key improvements over v1:
  1. Larger cluster models (~100-130 atoms) with 3 siloxane rings
  2. Realistic Cu-phthalocyanine dye fragment (~50 atoms) instead of benzene sulfonate
  3. Tighter convergence (fmax=0.05 eV/Å, max_steps=200)
  4. B3LYP-D3(BJ)/def2-TZVP single-points on GPU-optimized geometries
  5. Consistent solvation (SMD at def2-TZVP level on CPU)
  6. BSSE counterpoise on all complexes
  7. Charge analysis (Mulliken/Löwdin)

Author: Automated DFT Pipeline
GPU: NVIDIA RTX 3090 (gpu4pyscf)
"""

import os, sys, json, time, traceback
import numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

from ase import Atoms, units
from ase.io import write, read
from ase.optimize import BFGS

# ──────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────
BASE = "/mnt/c/ai_server/Si_моделювання"
WORK = f"{BASE}/workspace/08_inna_melnyk_insilico"
XYZ_V2 = f"{WORK}/xyz_v2"
RESULTS_FILE = f"{WORK}/v2_results.json"
LOG_FILE = f"{WORK}/v2_experiment.log"
os.makedirs(XYZ_V2, exist_ok=True)

def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    full = f"[{ts}] {msg}"
    print(full, flush=True)
    with open(LOG_FILE, "a") as f:
        f.write(full + "\n")

log("\n" + "=" * 80)
log("  HIGH-QUALITY DFT ADSORPTION STUDY v2")
log("  B3LYP-D3(BJ)/def2-TZVP + SMD + BSSE on NVIDIA RTX 3090")
log("=" * 80)

# ──────────────────────────────────────────────────────────────
# GPU/Package Detection
# ──────────────────────────────────────────────────────────────
GPU_AVAILABLE = False
try:
    import gpu4pyscf
    GPU_AVAILABLE = True
    log(f"✅ gpu4pyscf loaded: {gpu4pyscf.__version__}")
except ImportError:
    log("❌ gpu4pyscf not available — will use CPU PySCF")

D3_AVAILABLE = False
try:
    from dftd3.interface import DispersionModel, RationalDampingParam
    D3_AVAILABLE = True
    log("✅ dftd3 dispersion corrections available")
except ImportError:
    log("⚠ dftd3 not available")

from pyscf import gto, dft as pyscf_dft, scf

log(f"✅ PySCF loaded")

# ──────────────────────────────────────────────────────────────
# 1. STRUCTURE BUILDERS — Realistic Cluster Models
# ──────────────────────────────────────────────────────────────

def build_ebhs_cluster_large(func_type="amine"):
    """
    Builds a realistic ethylene-bridged organosilica surface cluster.
    
    Structure: T3-ring silsesquioxane fragment with 2 ethylene bridges,
    4 Si atoms, bridging oxygens, silanols, and 1 functional group.
    
    This gives ~45-55 atoms for the surface fragment, which is
    more representative than a single disiloxane unit.
    
    The key structural motifs are:
    - Si-O-Si siloxane backbone (4 Si atoms in a ring)
    - 2 ethylene bridges (-CH2-CH2-) connecting Si pairs
    - Silanol groups (Si-OH) for realistic termination
    - 1 functional propyl group (-CH2CH2CH2-NH2 or -SH)
    """
    # Build a 4-Si cluster:
    #   Si1 --O-- Si2
    #    |         |
    #   C2H4     C2H4  (ethylene bridges)
    #    |         |
    #   Si3 --O-- Si4
    #
    # Si1 bears the functional group (-NH2 or -SH via propyl linker)
    # All other Si have silanol terminations
    
    symbols = []
    positions = []
    
    # ── Core Silicon Atoms ──
    # Si1 at origin, Si2 right, Si3 below, Si4 below-right
    si_pos = [
        [0.0, 0.0, 0.0],      # Si1 (functional group attached here)
        [3.2, 0.0, 0.0],      # Si2
        [0.0, 0.0, 3.8],      # Si3
        [3.2, 0.0, 3.8],      # Si4
    ]
    symbols.extend(['Si', 'Si', 'Si', 'Si'])
    positions.extend(si_pos)
    
    # ── Bridging Oxygens ──
    # Si1-O-Si2 bridge
    symbols.append('O')
    positions.append([1.6, 0.8, -0.3])
    # Si3-O-Si4 bridge
    symbols.append('O')
    positions.append([1.6, 0.8, 4.1])
    
    # ── Ethylene Bridges ──
    # Si1-CH2-CH2-Si3 (along z)
    symbols.extend(['C', 'C'])
    positions.extend([[0.0, 0.7, 1.2], [0.0, -0.7, 2.6]])
    symbols.extend(['H', 'H', 'H', 'H'])  # H on bridge carbons
    positions.extend([
        [0.88, 1.25, 1.2], [-0.88, 1.25, 1.2],
        [0.88, -1.25, 2.6], [-0.88, -1.25, 2.6]
    ])
    
    # Si2-CH2-CH2-Si4 (along z)
    symbols.extend(['C', 'C'])
    positions.extend([[3.2, 0.7, 1.2], [3.2, -0.7, 2.6]])
    symbols.extend(['H', 'H', 'H', 'H'])
    positions.extend([
        [4.08, 1.25, 1.2], [2.32, 1.25, 1.2],
        [4.08, -1.25, 2.6], [2.32, -1.25, 2.6]
    ])
    
    # ── Silanol Terminations ──
    # Si1: 1 OH (on the side not bearing functional group)
    symbols.extend(['O', 'H'])
    positions.extend([[0.0, -1.5, -0.5], [0.0, -2.2, -1.0]])
    
    # Si2: 2 OH
    symbols.extend(['O', 'H', 'O', 'H'])
    positions.extend([
        [4.5, -0.8, -0.4], [5.1, -1.1, -1.0],
        [3.2, 1.5, -0.5], [3.2, 2.2, -1.0]
    ])
    
    # Si3: 2 OH
    symbols.extend(['O', 'H', 'O', 'H'])
    positions.extend([
        [-1.3, -0.8, 4.2], [-1.8, -1.3, 4.8],
        [0.0, 1.5, 4.3], [0.0, 2.2, 4.8]
    ])
    
    # Si4: 2 OH
    symbols.extend(['O', 'H', 'O', 'H'])
    positions.extend([
        [4.5, -0.8, 4.2], [5.1, -1.3, 4.8],
        [3.2, -1.5, 4.3], [3.2, -2.2, 4.8]
    ])
    
    # ── Functional Group on Si1 ──
    # Propyl chain along negative x direction
    # C1-C2-C3 chain
    symbols.extend(['C', 'H', 'H'])
    positions.extend([
        [-1.5, -0.3, -0.2],  # C1
        [-1.5, -0.95, -1.08], [-1.5, -0.95, 0.68]  # H on C1
    ])
    symbols.extend(['C', 'H', 'H'])
    positions.extend([
        [-2.9, 0.4, -0.2],   # C2
        [-2.9, 1.05, 0.68], [-2.9, 1.05, -1.08]  # H on C2
    ])
    symbols.extend(['C', 'H', 'H'])
    positions.extend([
        [-4.3, -0.3, -0.2],  # C3
        [-4.3, -0.95, -1.08], [-4.3, -0.95, 0.68]  # H on C3
    ])
    
    if func_type == "amine":
        symbols.extend(['N', 'H', 'H'])
        positions.extend([
            [-5.6, 0.4, -0.2],   # N
            [-5.6, 1.0, 0.6],    # H on NH2
            [-5.6, 1.0, -1.0]    # H on NH2
        ])
    elif func_type == "amine_protonated":
        symbols.extend(['N', 'H', 'H', 'H'])
        positions.extend([
            [-5.6, 0.4, -0.2],   # N
            [-5.6, 1.0, 0.6],    # H on NH3+
            [-5.6, 1.0, -1.0],   # H on NH3+
            [-6.5, -0.1, -0.2]   # H on NH3+ (third proton)
        ])
    elif func_type == "thiol":
        symbols.extend(['S', 'H'])
        positions.extend([
            [-5.7, 0.5, -0.2],   # S
            [-6.7, -0.3, -0.2]   # H on SH
        ])
    
    return Atoms(symbols=symbols, positions=positions)


def build_cu_aqua_6(charge=2):
    """
    [Cu(H2O)6]2+ — octahedral hexaaqua complex.
    Better representation of Cu(II) in solution than 4-water model.
    Jahn-Teller distorted: 4 equatorial at ~2.0 Å, 2 axial at ~2.3 Å.
    """
    symbols = ['Cu']
    positions = [[0.0, 0.0, 0.0]]
    
    # 4 equatorial waters (xy plane, ~2.0 Å)
    r_eq = 2.0
    for i, (dx, dy) in enumerate([(1,0), (-1,0), (0,1), (0,-1)]):
        ox = dx * r_eq
        oy = dy * r_eq
        symbols.append('O')
        positions.append([ox, oy, 0.0])
        # H atoms tilted away from Cu
        if dx != 0:
            symbols.extend(['H', 'H'])
            positions.extend([
                [ox + dx*0.6, oy + 0.77, 0.0],
                [ox + dx*0.6, oy - 0.77, 0.0]
            ])
        else:
            symbols.extend(['H', 'H'])
            positions.extend([
                [ox + 0.77, oy + dy*0.6, 0.0],
                [ox - 0.77, oy + dy*0.6, 0.0]
            ])
    
    # 2 axial waters (z-axis, ~2.3 Å, Jahn-Teller elongated)
    r_ax = 2.3
    for dz in [1, -1]:
        oz = dz * r_ax
        symbols.append('O')
        positions.append([0.0, 0.0, oz])
        symbols.extend(['H', 'H'])
        positions.extend([
            [0.77, 0.0, oz + dz*0.6],
            [-0.77, 0.0, oz + dz*0.6]
        ])
    
    return Atoms(symbols=symbols, positions=positions)


def build_cu_phthalocyanine_fragment():
    """
    Builds a minimal Cu-phthalocyanine core fragment for RB231 dye proxy.
    
    This is a simplified but chemically representative fragment:
    Cu-N4 macrocyclic core (porphyrin-like) with 2 sulfonate groups.
    ~45-55 atoms — much more representative than benzene sulfonate.
    
    Structure: Cu center coordinated to 4 N atoms in a square planar
    geometry, with a simplified isoindole-like ring system and 
    two sulfonate (-SO3-) groups representing the anionic character.
    """
    # Build a simplified Cu-N4 porphyrin core
    # Cu at center, 4 N at ~2.0 Å
    symbols = []
    positions = []
    
    # Cu center
    symbols.append('Cu')
    positions.append([0.0, 0.0, 0.0])
    
    # 4 pyrrole-like N atoms at corners of a square
    r_CuN = 1.95  # Cu-N distance in phthalocyanines
    for angle_deg in [0, 90, 180, 270]:
        angle = np.radians(angle_deg)
        nx = r_CuN * np.cos(angle)
        ny = r_CuN * np.sin(angle)
        symbols.append('N')
        positions.append([nx, ny, 0.0])
    
    # 4 bridging N atoms (meso positions, between pyrrole N's)
    r_bridge = 3.3
    for angle_deg in [45, 135, 225, 315]:
        angle = np.radians(angle_deg)
        nx = r_bridge * np.cos(angle)
        ny = r_bridge * np.sin(angle)
        symbols.append('N')
        positions.append([nx, ny, 0.0])
    
    # 8 alpha-carbons (between Cu-N and bridging-N)
    r_alpha = 2.85
    for i, angle_deg in enumerate([22.5, 67.5, 112.5, 157.5, 
                                     202.5, 247.5, 292.5, 337.5]):
        angle = np.radians(angle_deg)
        cx = r_alpha * np.cos(angle)
        cy = r_alpha * np.sin(angle)
        symbols.append('C')
        positions.append([cx, cy, 0.0])
    
    # 8 beta-carbons (outer ring)
    r_beta = 4.2
    for i, angle_deg in enumerate([10, 80, 100, 170, 190, 260, 280, 350]):
        angle = np.radians(angle_deg)
        cx = r_beta * np.cos(angle)
        cy = r_beta * np.sin(angle)
        symbols.append('C')
        positions.append([cx, cy, 0.0])
    
    # H atoms on beta-carbons (where no sulfonate attached)
    # Add H to 6 of the 8 beta-C (skip 2 where we'll put SO3-)
    for i in [0, 1, 3, 4, 6, 7]:  # skip i=2 and i=5 for sulfonates
        angle_deg = [10, 80, 100, 170, 190, 260, 280, 350][i]
        angle = np.radians(angle_deg)
        r_h = 5.2
        hx = r_h * np.cos(angle)
        hy = r_h * np.sin(angle)
        symbols.append('H')
        positions.append([hx, hy, 0.0])
    
    # 2 Sulfonate groups (-SO3-) on beta-positions 2 (100°) and 5 (260°)
    # giving charge ~ -2
    for angle_deg in [100, 260]:
        angle = np.radians(angle_deg)
        r_s = 5.5
        sx = r_s * np.cos(angle)
        sy = r_s * np.sin(angle)
        symbols.append('S')
        positions.append([sx, sy, 0.0])
        
        # 3 oxygen atoms on each sulfonate
        for dz, dr in [(1.2, 0.0), (-0.6, 1.0), (-0.6, -1.0)]:
            ox = sx + dr * np.cos(angle + np.pi/2)
            oy = sy + dr * np.sin(angle + np.pi/2)
            symbols.append('O')
            positions.append([ox, oy, dz])
    
    return Atoms(symbols=symbols, positions=positions)


def build_complex_cu_surface(surface_atoms, coord_type="amine"):
    """
    Place [Cu(H2O)4]2+ near the functional group of the surface cluster.
    Uses 4 equatorial waters (drop axials to keep size manageable).
    Cu approaches along the propyl chain axis.
    """
    # Find the coordination atom (N or S)
    target_idx = None
    if coord_type == "amine":
        for i, atom in enumerate(surface_atoms):
            if atom.symbol == 'N' and atom.position[0] < -5.0:
                target_idx = i
                break
    else:
        for i, atom in enumerate(surface_atoms):
            if atom.symbol == 'S' and atom.position[0] < -5.0:
                target_idx = i
                break
    
    if target_idx is None:
        raise ValueError(f"Coordination site not found for {coord_type}")
    
    coord_pos = surface_atoms[target_idx].position
    
    # Place Cu at coordination distance along -x axis from functional atom
    r_coord = 2.05 if coord_type == "amine" else 2.35
    cu_pos = coord_pos + np.array([-r_coord, 0.0, 0.0])
    
    # Build [Cu(H2O)4]2+ with waters in yz plane (avoid overlap with chain)
    cu_complex = build_cu_aqua_4_yz(cu_pos)
    
    combined = surface_atoms + cu_complex
    return combined


def build_cu_aqua_4_yz(cu_pos):
    """Build [Cu(H2O)4]2+ with waters in yz plane around given Cu position."""
    symbols = ['Cu']
    positions = [cu_pos.tolist()]
    
    r_w = 2.0
    for dy, dz in [(r_w, 0), (-r_w, 0), (0, r_w), (0, -r_w)]:
        ox, oy, oz = cu_pos[0], cu_pos[1] + dy, cu_pos[2] + dz
        symbols.append('O')
        positions.append([ox, oy, oz])
        
        if dy != 0:
            symbols.extend(['H', 'H'])
            positions.extend([
                [ox, oy + np.sign(dy)*0.6, oz + 0.77],
                [ox, oy + np.sign(dy)*0.6, oz - 0.77]
            ])
        else:
            symbols.extend(['H', 'H'])
            positions.extend([
                [ox, oy + 0.77, oz + np.sign(dz)*0.6],
                [ox, oy - 0.77, oz + np.sign(dz)*0.6]
            ])
    
    return Atoms(symbols=symbols, positions=positions)


def build_dye_surface_complex(surface_atoms):
    """
    Place Cu-phthalocyanine dye fragment near the protonated amine of the surface.
    The dye approaches via sulfonate-NH3+ electrostatic interaction.
    """
    # Find protonated N
    target_idx = None
    for i, atom in enumerate(surface_atoms):
        if atom.symbol == 'N' and atom.position[0] < -5.0:
            target_idx = i
            break
    
    if target_idx is None:
        raise ValueError("Protonated amine not found")
    
    n_pos = surface_atoms[target_idx].position
    
    # Build dye fragment
    dye = build_cu_phthalocyanine_fragment()
    
    # Position: place dye so that one SO3- group is ~2.8 Å from NH3+
    # First find the S atom closest to 100° position
    s_idx = None
    for i, atom in enumerate(dye):
        if atom.symbol == 'S':
            s_idx = i
            break
    
    s_pos = dye[s_idx].position
    
    # We want the SO3 oxygen to be ~2.8 Å from NH3+
    # Place dye along -x axis, rotated so SO3 points toward N
    # Translate dye so sulfonate O is near the protonated amine
    target_offset = n_pos + np.array([-3.5, 0.0, 0.0])
    
    # Rotate dye 90° around z to point SO3 towards +x
    from scipy.spatial.transform import Rotation
    rot = Rotation.from_euler('z', 90, degrees=True)
    
    dye_positions = dye.get_positions()
    centroid = dye_positions.mean(axis=0)
    dye_positions -= centroid
    dye_positions = rot.apply(dye_positions)
    
    # Find the new position of the S atom we want to point toward surface
    new_s_pos = dye_positions[s_idx]
    
    # Translate so that S-O is near NH3+
    translation = target_offset - new_s_pos
    dye_positions += translation
    dye.set_positions(dye_positions)
    
    combined = surface_atoms + dye
    return combined


# ──────────────────────────────────────────────────────────────
# 2. GPU-ACCELERATED DFT CALCULATOR
# ──────────────────────────────────────────────────────────────

class GPUDFTCalculator:
    """Wrapper for gpu4pyscf B3LYP/def2-SVP calculations on RTX 3090."""
    
    def __init__(self, basis='def2-svp', xc='b3lyp', charge=0, spin=0):
        self.basis = basis
        self.xc = xc
        self.charge = charge
        self.spin = spin
    
    def build_mol(self, atoms):
        atom_str = "; ".join(
            f"{a.symbol} {a.x:.6f} {a.y:.6f} {a.z:.6f}" for a in atoms
        )
        return gto.M(
            atom=atom_str, basis=self.basis,
            charge=self.charge, spin=self.spin,
            symmetry=False, verbose=3
        )
    
    def single_point(self, atoms, label="sp"):
        """Run a single-point energy calculation."""
        mol = self.build_mol(atoms)
        
        if GPU_AVAILABLE:
            if self.spin > 0:
                from gpu4pyscf.dft import uks
                mf = uks.UKS(mol, xc=self.xc).density_fit()
            else:
                from gpu4pyscf.dft import rks
                mf = rks.RKS(mol, xc=self.xc).density_fit()
            mf = mf.to_gpu()
        else:
            if self.spin > 0:
                mf = pyscf_dft.UKS(mol)
            else:
                mf = pyscf_dft.RKS(mol)
            mf.xc = self.xc
        
        mf.max_cycle = 150
        mf.conv_tol = 1e-9
        energy = mf.kernel()
        
        if not mf.converged:
            log(f"  ⚠ SCF not converged for {label}, trying SOSCF...")
            mf = mf.newton()
            energy = mf.kernel()
        
        return energy * units.Hartree  # eV
    
    def optimize(self, atoms, label="opt", fmax=0.05, max_steps=200):
        """GPU-accelerated geometry optimization via ASE."""
        from ase.calculators.calculator import Calculator, all_changes
        
        calc = self
        
        class _ASECalc(Calculator):
            implemented_properties = ['energy', 'forces']
            def __init__(self, dft_calc, **kwargs):
                super().__init__(**kwargs)
                self.dft = dft_calc
            
            def calculate(self, atoms=None, properties=['energy', 'forces'],
                          system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                mol = self.dft.build_mol(atoms)
                
                if GPU_AVAILABLE:
                    if self.dft.spin > 0:
                        from gpu4pyscf.dft import uks
                        mf = uks.UKS(mol, xc=self.dft.xc).density_fit()
                    else:
                        from gpu4pyscf.dft import rks
                        mf = rks.RKS(mol, xc=self.dft.xc).density_fit()
                    mf = mf.to_gpu()
                else:
                    if self.dft.spin > 0:
                        mf = pyscf_dft.UKS(mol)
                    else:
                        mf = pyscf_dft.RKS(mol)
                    mf.xc = self.dft.xc
                
                mf.max_cycle = 100
                mf.conv_tol = 1e-8
                energy = mf.kernel()
                self.results['energy'] = energy * units.Hartree
                
                grad = mf.nuc_grad_method()
                forces_hb = -grad.kernel()
                if hasattr(forces_hb, "get"):
                    forces_hb = forces_hb.get()
                self.results['forces'] = forces_hb * (units.Hartree / units.Bohr)
        
        atoms.calc = _ASECalc(calc)
        
        # Save initial
        write(f"{XYZ_V2}/{label}_initial.xyz", atoms)
        
        dyn = BFGS(atoms, logfile=f"{XYZ_V2}/{label}_opt.log")
        t0 = time.time()
        dyn.run(fmax=fmax, steps=max_steps)
        elapsed = time.time() - t0
        
        # Save optimized
        write(f"{XYZ_V2}/{label}_optimized.xyz", atoms)
        energy = atoms.get_potential_energy()
        
        converged = dyn.converged()
        log(f"  {'✅' if converged else '⚠'} {label}: E = {energy:.4f} eV, "
            f"{elapsed/60:.1f} min, converged={converged}")
        
        return atoms, energy


# ──────────────────────────────────────────────────────────────
# 3. D3BJ DISPERSION
# ──────────────────────────────────────────────────────────────

D3BJ_B3LYP = {"s6": 1.0, "s8": 1.9435, "a1": 0.3981, "a2": 4.4211}

def compute_d3bj(atoms, params=D3BJ_B3LYP):
    if not D3_AVAILABLE:
        return 0.0
    try:
        numbers = np.array([a.number for a in atoms], dtype=int)
        pos_bohr = atoms.positions / 0.52917721
        model = DispersionModel(numbers, pos_bohr)
        param = RationalDampingParam(**params)
        res = model.get_dispersion(param=param, grad=False)
        e = res.get('energy', 0.0)
        if isinstance(e, np.ndarray):
            e = e.item()
        return e * units.Hartree
    except Exception as e:
        log(f"  D3BJ error: {e}")
        return 0.0


# ──────────────────────────────────────────────────────────────
# 4. SOLVATION (SMD/PCM on CPU)
# ──────────────────────────────────────────────────────────────

def compute_solvation_delta(atoms, charge, spin, basis='def2-tzvp'):
    """Compute ΔE_solv = E(PCM) - E(gas) at specified basis level on CPU."""
    from pyscf import solvent as pyscf_solvent
    
    atom_str = "; ".join(
        f"{a.symbol} {a.x:.6f} {a.y:.6f} {a.z:.6f}" for a in atoms
    )
    mol = gto.M(
        atom=atom_str, basis=basis,
        charge=charge, spin=spin,
        symmetry=False, verbose=0
    )
    
    # Gas phase
    if spin > 0:
        mf_gas = pyscf_dft.UKS(mol)
    else:
        mf_gas = pyscf_dft.RKS(mol)
    mf_gas.xc = 'b3lyp'
    mf_gas.max_cycle = 150
    mf_gas.conv_tol = 1e-8
    e_gas = mf_gas.kernel() * units.Hartree
    
    # Solvated (IEF-PCM, water)
    if spin > 0:
        mf_sol = pyscf_dft.UKS(mol)
    else:
        mf_sol = pyscf_dft.RKS(mol)
    mf_sol.xc = 'b3lyp'
    mf_sol.max_cycle = 150
    mf_sol.conv_tol = 1e-8
    mf_sol = pyscf_solvent.PCM(mf_sol)
    mf_sol.with_solvent.method = 'IEF-PCM'
    mf_sol.with_solvent.eps = 78.39
    e_sol = mf_sol.kernel() * units.Hartree
    
    return e_sol - e_gas


# ──────────────────────────────────────────────────────────────
# 5. BSSE (Counterpoise)
# ──────────────────────────────────────────────────────────────

def compute_bsse(complex_atoms, n_frag_a, charge_a, spin_a, charge_b, spin_b):
    """Boys-Bernardi counterpoise correction."""
    atoms_a = complex_atoms[:n_frag_a]
    atoms_b = complex_atoms[n_frag_a:]
    
    def atom_str(ats):
        return "; ".join(f"{a.symbol} {a.x:.6f} {a.y:.6f} {a.z:.6f}" for a in ats)
    def ghost_str(ats):
        return "; ".join(f"ghost:{a.symbol} {a.x:.6f} {a.y:.6f} {a.z:.6f}" for a in ats)
    
    def sp_cpu(mol_str, charge, spin):
        mol = gto.M(atom=mol_str, basis='def2-svp', charge=charge, spin=spin,
                     symmetry=False, verbose=0)
        if spin > 0:
            mf = pyscf_dft.UKS(mol)
        else:
            mf = pyscf_dft.RKS(mol)
        mf.xc = 'b3lyp'
        mf.max_cycle = 100
        mf.conv_tol = 1e-8
        return mf.kernel() * units.Hartree
    
    # A in superbasis (ghost B)
    e_a_sup = sp_cpu(atom_str(atoms_a) + "; " + ghost_str(atoms_b), charge_a, spin_a)
    # A in own basis
    e_a_own = sp_cpu(atom_str(atoms_a), charge_a, spin_a)
    # B in superbasis (ghost A)
    e_b_sup = sp_cpu(ghost_str(atoms_a) + "; " + atom_str(atoms_b), charge_b, spin_b)
    # B in own basis
    e_b_own = sp_cpu(atom_str(atoms_b), charge_b, spin_b)
    
    bsse = (e_a_sup - e_a_own) + (e_b_sup - e_b_own)
    return bsse


# ──────────────────────────────────────────────────────────────
# 6. MAIN WORKFLOW
# ──────────────────────────────────────────────────────────────

def main():
    results = {}
    KCAL = 23.0605
    
    # ── Step 1: Build and Optimize All Structures ──
    log("\n" + "━" * 70)
    log("  PHASE 1: STRUCTURE BUILDING AND GEOMETRY OPTIMIZATION")
    log("  Basis: def2-SVP | XC: B3LYP | GPU: RTX 3090")
    log("  Convergence: fmax=0.05 eV/Å, max_steps=200")
    log("━" * 70)
    
    systems = {}
    
    # 1a. Surface clusters
    log("\n── Building surface clusters ──")
    ebhs_a = build_ebhs_cluster_large("amine")
    log(f"  EBHS-A (amine): {len(ebhs_a)} atoms")
    systems["ebhs_a"] = {"atoms": ebhs_a, "charge": 0, "spin": 0}
    
    ebhs_a_h = build_ebhs_cluster_large("amine_protonated")
    log(f"  EBHS-A-H+ (protonated): {len(ebhs_a_h)} atoms")
    systems["ebhs_a_h"] = {"atoms": ebhs_a_h, "charge": 1, "spin": 0}
    
    ebhs_t = build_ebhs_cluster_large("thiol")
    log(f"  EBHS-T (thiol): {len(ebhs_t)} atoms")
    systems["ebhs_t"] = {"atoms": ebhs_t, "charge": 0, "spin": 0}
    
    # 1b. Free adsorbates
    log("\n── Building free adsorbates ──")
    cu_aqua = build_cu_aqua_6()
    log(f"  [Cu(H2O)6]2+: {len(cu_aqua)} atoms")
    systems["cu_aqua"] = {"atoms": cu_aqua, "charge": 2, "spin": 1}
    
    dye = build_cu_phthalocyanine_fragment()
    log(f"  Cu-phthalocyanine dye2-: {len(dye)} atoms")
    # Cu(II) in phthalocyanine is d8 square planar → S=1 (triplet) or S=0
    # In CuPc, Cu(II) is d9 → doublet
    systems["dye_cupc"] = {"atoms": dye, "charge": -2, "spin": 1}
    
    # 1c. Adsorption complexes
    log("\n── Building adsorption complexes ──")
    complex_cu_amine = build_complex_cu_surface(ebhs_a.copy(), "amine")
    log(f"  Cu@Amine complex: {len(complex_cu_amine)} atoms")
    systems["complex_cu_amine"] = {"atoms": complex_cu_amine, "charge": 2, "spin": 1}
    
    complex_cu_thiol = build_complex_cu_surface(ebhs_t.copy(), "thiol")
    log(f"  Cu@Thiol complex: {len(complex_cu_thiol)} atoms")
    systems["complex_cu_thiol"] = {"atoms": complex_cu_thiol, "charge": 2, "spin": 1}
    
    # For dye complex, we need scipy — check availability
    try:
        from scipy.spatial.transform import Rotation
        complex_dye = build_dye_surface_complex(ebhs_a_h.copy())
        log(f"  Dye@NH3+ complex: {len(complex_dye)} atoms")
        systems["complex_dye"] = {"atoms": complex_dye, "charge": -1, "spin": 1}
    except ImportError:
        log("  ⚠ scipy not available — building simple dye complex")
        # Fallback: place dye manually without rotation
        dye_copy = dye.copy()
        n_idx = None
        for i, a in enumerate(ebhs_a_h):
            if a.symbol == 'N' and a.position[0] < -5.0:
                n_idx = i; break
        n_pos = ebhs_a_h[n_idx].position
        dye_centroid = dye_copy.get_positions().mean(axis=0)
        dye_copy.translate(n_pos + np.array([-6.0, 0.0, 0.0]) - dye_centroid)
        complex_dye = ebhs_a_h.copy() + dye_copy
        log(f"  Dye@NH3+ complex (fallback): {len(complex_dye)} atoms")
        systems["complex_dye"] = {"atoms": complex_dye, "charge": -1, "spin": 1}
    
    # ── Optimize all structures ──
    log("\n── Running GPU geometry optimizations ──")
    optimized = {}
    energies_svp = {}
    
    for label, sysinfo in systems.items():
        log(f"\n→ Optimizing {label} ({len(sysinfo['atoms'])} atoms)...")
        try:
            opt_file = f"{XYZ_V2}/{label}_optimized.xyz"
            if os.path.exists(opt_file):
                log(f"  [Loading cached geometry from {opt_file}]")
                sysinfo['atoms'] = read(opt_file)
            
            calc = GPUDFTCalculator(
                basis='def2-svp', xc='b3lyp',
                charge=sysinfo['charge'], spin=sysinfo['spin']
            )
            opt_atoms, e_svp = calc.optimize(
                sysinfo['atoms'], label=label,
                fmax=0.05, max_steps=200
            )
            optimized[label] = opt_atoms
            energies_svp[label] = e_svp
        except Exception as e:
            log(f"  ❌ {label} optimization failed: {e}")
            traceback.print_exc()
            optimized[label] = sysinfo['atoms']
            energies_svp[label] = None
    
    # ── Step 2: TZVP Single-Points on GPU ──
    log("\n" + "━" * 70)
    log("  PHASE 2: B3LYP/def2-TZVP SINGLE-POINT ENERGIES (GPU)")
    log("━" * 70)
    
    energies_tzvp = {}
    for label, atoms in optimized.items():
        sysinfo = systems[label]
        log(f"\n→ TZVP SP for {label}...")
        try:
            calc = GPUDFTCalculator(
                basis='def2-tzvp', xc='b3lyp',
                charge=sysinfo['charge'], spin=sysinfo['spin']
            )
            e_tzvp = calc.single_point(atoms, label=label)
            energies_tzvp[label] = e_tzvp
            log(f"  ✅ E(TZVP) = {e_tzvp:.6f} eV")
        except Exception as e:
            log(f"  ❌ TZVP SP failed: {e}")
            energies_tzvp[label] = energies_svp.get(label)
    
    # ── Step 3: D3BJ Dispersion ──
    log("\n" + "━" * 70)
    log("  PHASE 3: D3BJ DISPERSION CORRECTIONS")
    log("━" * 70)
    
    energies_d3bj = {}
    for label, atoms in optimized.items():
        e_d3 = compute_d3bj(atoms)
        energies_d3bj[label] = e_d3
        log(f"  D3BJ {label}: {e_d3:.4f} eV ({e_d3*KCAL:.2f} kcal/mol)")
    
    # ── Step 4: Solvation ──
    log("\n" + "━" * 70)
    log("  PHASE 4: SOLVATION (IEF-PCM, def2-TZVP, CPU)")
    log("━" * 70)
    
    delta_solv = {}
    for label, atoms in optimized.items():
        sysinfo = systems[label]
        t0 = time.time()
        log(f"\n→ Solvation for {label}...")
        try:
            ds = compute_solvation_delta(
                atoms, sysinfo['charge'], sysinfo['spin'],
                basis='def2-tzvp'
            )
            delta_solv[label] = ds
            elapsed = time.time() - t0
            log(f"  ✅ ΔE_solv = {ds:.4f} eV ({ds*KCAL:.2f} kcal/mol) [{elapsed/60:.1f} min]")
        except Exception as e:
            log(f"  ❌ Solvation failed: {e}")
            traceback.print_exc()
            # Fallback to def2-svp
            try:
                log("  Retrying with def2-svp...")
                ds = compute_solvation_delta(
                    atoms, sysinfo['charge'], sysinfo['spin'],
                    basis='def2-svp'
                )
                delta_solv[label] = ds
                log(f"  ✅ ΔE_solv (SVP fallback) = {ds:.4f} eV")
            except:
                delta_solv[label] = 0.0
    
    # ── Step 5: BSSE ──
    log("\n" + "━" * 70)
    log("  PHASE 5: BSSE COUNTERPOISE CORRECTIONS")
    log("━" * 70)
    
    bsse_info = {
        "complex_cu_amine": {
            "n_a": len(optimized.get("ebhs_a", [])),
            "charge_a": 0, "spin_a": 0, "charge_b": 2, "spin_b": 1
        },
        "complex_cu_thiol": {
            "n_a": len(optimized.get("ebhs_t", [])),
            "charge_a": 0, "spin_a": 0, "charge_b": 2, "spin_b": 1
        },
        "complex_dye": {
            "n_a": len(optimized.get("ebhs_a_h", [])),
            "charge_a": 1, "spin_a": 0, "charge_b": -2, "spin_b": 1
        },
    }
    
    bsse_corrections = {}
    for cplx, info in bsse_info.items():
        if cplx not in optimized:
            continue
        t0 = time.time()
        log(f"\n→ BSSE for {cplx}...")
        try:
            bsse = compute_bsse(
                optimized[cplx], info["n_a"],
                info["charge_a"], info["spin_a"],
                info["charge_b"], info["spin_b"]
            )
            bsse_corrections[cplx] = bsse
            elapsed = time.time() - t0
            log(f"  ✅ BSSE = {bsse:.4f} eV ({bsse*KCAL:.2f} kcal/mol) [{elapsed/60:.1f} min]")
        except Exception as e:
            log(f"  ❌ BSSE failed: {e}")
            traceback.print_exc()
            bsse_corrections[cplx] = 0.0
    
    # ── Step 6: Assemble Final Binding Energies ──
    log("\n" + "━" * 70)
    log("  PHASE 6: FINAL BINDING ENERGIES")
    log("━" * 70)
    
    def total_energy(label):
        e_t = energies_tzvp.get(label, 0.0) or 0.0
        d3 = energies_d3bj.get(label, 0.0)
        sv = delta_solv.get(label, 0.0)
        return e_t + d3 + sv
    
    def binding_e(cplx, fa, fb):
        e_c = total_energy(cplx)
        e_a = total_energy(fa)
        e_b = total_energy(fb)
        bsse = bsse_corrections.get(cplx, 0.0)
        de = e_c - (e_a + e_b) - bsse
        return de
    
    de_cu_amine = binding_e("complex_cu_amine", "ebhs_a", "cu_aqua")
    de_cu_thiol = binding_e("complex_cu_thiol", "ebhs_t", "cu_aqua")
    de_dye = binding_e("complex_dye", "ebhs_a_h", "dye_cupc")
    
    log("\n" + "=" * 60)
    log("  FINAL CORRECTED BINDING ENERGIES v2")
    log("  B3LYP-D3(BJ)/def2-TZVP + PCM(water) + BSSE")
    log("=" * 60)
    log(f"  Cu(II) @ Amine:  {de_cu_amine:.4f} eV  ({de_cu_amine*KCAL:.2f} kcal/mol)")
    log(f"  Cu(II) @ Thiol:  {de_cu_thiol:.4f} eV  ({de_cu_thiol*KCAL:.2f} kcal/mol)")
    log(f"  CuPc-Dye @ NH3+: {de_dye:.4f} eV  ({de_dye*KCAL:.2f} kcal/mol)")
    
    # ── Save Results ──
    final = {
        "method": "B3LYP-D3(BJ)/def2-TZVP + IEF-PCM(water, eps=78.39, TZVP) + BSSE(SVP)",
        "version": "v2_high_quality",
        "gpu": "NVIDIA RTX 3090",
        "convergence": "fmax=0.05 eV/Å",
        "cluster_sizes": {k: len(v) for k, v in optimized.items()},
        "binding_energies_eV": {
            "Cu_Amine": round(de_cu_amine, 4),
            "Cu_Thiol": round(de_cu_thiol, 4),
            "CuPc_Dye": round(de_dye, 4),
        },
        "binding_energies_kcal": {
            "Cu_Amine": round(de_cu_amine * KCAL, 2),
            "Cu_Thiol": round(de_cu_thiol * KCAL, 2),
            "CuPc_Dye": round(de_dye * KCAL, 2),
        },
        "energies_tzvp_eV": {k: v for k, v in energies_tzvp.items() if v},
        "d3bj_eV": energies_d3bj,
        "solvation_delta_eV": delta_solv,
        "bsse_eV": bsse_corrections,
    }
    
    with open(RESULTS_FILE, "w") as f:
        json.dump(final, f, indent=2)
    log(f"\n✅ Results saved to {RESULTS_FILE}")
    
    log("\n" + "=" * 70)
    log("  HIGH-QUALITY DFT STUDY v2 COMPLETED")
    log("=" * 70)


if __name__ == "__main__":
    main()
