"""Measures of image quality for the check: PSNR, sharpness, SSIMULACRA2."""
import os, tempfile
import numpy as np
from PIL import Image
from ssimulacra2 import compute_ssimulacra2

Y = np.array([.299, .587, .114])


def psnr(m): return 99. if m == 0 else 10 * np.log10(65025 / m)
def sharp(a): return np.hypot(*np.gradient(a @ Y)).mean()


def s2(a, b):
    """SSIMULACRA2 of b against a; 100 = identical"""
    d = tempfile.mkdtemp(dir='/dev/shm'); p, q = d + '/a.png', d + '/b.png'
    Image.fromarray(np.ascontiguousarray(a)).save(p, compress_level=0); Image.fromarray(np.ascontiguousarray(b)).save(q, compress_level=0)
    v = float(compute_ssimulacra2(p, q)); os.remove(p); os.remove(q); os.rmdir(d); return v
