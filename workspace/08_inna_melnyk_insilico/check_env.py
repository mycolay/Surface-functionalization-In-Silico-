#!/usr/bin/env python3
"""Check environment and available packages."""
import sys
print(f"Python: {sys.version}")

pkgs = ['gpu4pyscf', 'pyscf', 'ase', 'numpy', 'dftd3']
for p in pkgs:
    try:
        mod = __import__(p)
        ver = getattr(mod, '__version__', 'unknown')
        print(f"  {p}: {ver}")
    except ImportError:
        print(f"  {p}: NOT INSTALLED")

# Check GPU
try:
    import cupy
    print(f"  cupy: {cupy.__version__}")
    print(f"  CUDA devices: {cupy.cuda.runtime.getDeviceCount()}")
    for i in range(cupy.cuda.runtime.getDeviceCount()):
        props = cupy.cuda.runtime.getDeviceProperties(i)
        print(f"    GPU {i}: {props['name'].decode()}")
except Exception as e:
    print(f"  cupy/CUDA: {e}")

# Check what xc functionals gpu4pyscf supports
try:
    from gpu4pyscf.dft import rks
    from pyscf import gto
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
    for xc in ['b3lyp', 'wb97x-d', 'wb97xd', 'wb97x', 'wb97xd3', 'wb97x-d3', 'pbe0', 'm06-2x', 'cam-b3lyp']:
        try:
            mf = rks.RKS(mol, xc=xc).density_fit()
            mf = mf.to_gpu()
            mf.max_cycle = 1
            mf.kernel()
            print(f"  XC '{xc}': SUPPORTED on GPU")
        except Exception as e:
            print(f"  XC '{xc}': {str(e)[:60]}")
except Exception as e:
    print(f"  gpu4pyscf XC test: {e}")
