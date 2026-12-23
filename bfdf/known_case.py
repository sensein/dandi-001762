"""Test on a known answer: a real bright-field slide gets inverted contrast, blur and noise, is moved by a known affine with scipy (not the resampler used in the measurement), is written as .jp2, and goes through all steps.
python known_case.py [workers]  ->  out/known_case.json"""
import json
import multiprocessing as mp
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np
from scipy import ndimage as nd

from coarse import coarse, rot
from common import OUT, app, fit, gray, jp2, path, read, tmp
from fit import load
from measure import pair

CASES = ((1, 's69n', rot(-.35) @ np.diag([.99795, .99895]), (812.37, 431.81), (17900, 26900), 1.),
         (2, 's72n', rot(90.6) @ np.diag([.9979, .9990]), (19400.63, 215.44), (23500, 19900), 1.),
         (3, 's71n', rot(.12) @ np.diag([.99783, .99890]), (1200.25, 64.6), (18600, 26100), .35))


def tile(a):
    b, x, y = a
    return x, y, read(jp2(b), x, y, 1024, 1024, 0, 255)


def make(i, b, A, o, size, strength, workers):
    n, J = f'syn{i}DF', jp2(b)
    a = np.zeros((J.H + 1024, J.W + 1024, 3), np.uint8)
    with ProcessPoolExecutor(workers) as ex:
        for x, y, v in ex.map(tile, [(b, x, y) for y in range(0, J.H, 1024) for x in range(0, J.W, 1024)]):
            a[y:y + 1024, x:x + 1024] = v
    g = gray(a[:J.H, :J.W])
    f = 60 * strength * np.clip((205 - g) / 120, 0, 1.6) ** 1.6 + 3
    f[g >= 253] = 0
    f = nd.spline_filter(nd.gaussian_filter(f, .8), 3, output=np.float32)
    I = np.linalg.inv(A)
    M, off, out = I[::-1, ::-1], (-I @ np.array(o))[::-1], np.zeros(size, np.float32)

    def strip(y):
        h = min(1024, size[0] - y)
        out[y:y + h] = nd.affine_transform(f, M, off + M @ np.array([y, 0]), output_shape=(h, size[1]), order=3, prefilter=False, output=np.float32)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(strip, range(0, size[0], 1024)))
    noise = np.random.default_rng(i).normal(0, 1.5, (*size, 1)).astype(np.float32)
    rgb = np.clip(np.rint(np.stack([out * .8, out * .9, out * 1.1], 2) + noise), 0, 255).astype(np.uint8)
    t = f'{tmp()}/{n}.ppm'
    cv2.imwrite(t, rgb[..., ::-1])
    os.makedirs(OUT + '/known', exist_ok=True)
    subprocess.run(['opj_compress', '-i', t, '-o', path(n), '-r', '20', '-I', '-n', '8', '-threads', str(workers)], check=True, capture_output=True)
    os.remove(t)
    return n


if __name__ == '__main__':
    workers, res = int(sys.argv[1]) if len(sys.argv) > 1 else 4, []
    for i, b, A, o, size, strength in CASES:
        n = make(i, b, A, o, size, strength, workers)
        c = coarse(b, n, (-2, -1, 0, 1, 2))
        with ProcessPoolExecutor(workers, mp_context=mp.get_context('fork')) as ex:
            print(pair(ex, b, n, c['T'], 1024), flush=True)
        P, Q, *_ = load(f'{b}__{n}')
        os.remove(f'{OUT}/dense/{b}__{n}.npz')   # so that fit.py does not take the test for a pair
        true = np.c_[A, o]
        for kind in ('similarity', 'affine'):
            e = np.linalg.norm(app(fit(P, Q, kind), P) - app(true, P), axis=1)
            res.append(dict(case=i, slide=b, kind=kind, windows=len(P), error_median_px=round(float(np.median(e)), 3), error_max_px=round(float(e.max()), 3)))
            print(res[-1], flush=True)
    json.dump(res, open(OUT + '/known_case.json', 'w'), indent=1)
