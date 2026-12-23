"""Step 2: local shifts at full resolution on a grid of tissue windows.
Level 4 finds rotation and shift, level 2 searches +-160 px around it, level 0 (512 px windows) +-14 px around that. Two features are used; fit.py keeps windows where both agree.
python measure.py WORKERS [bright:dark ...]  ->  out/dense/<bright>__<dark>.npz"""
import glob
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from common import OUT, app, edges, fit, gray, jp2, read, tissue, warped


def dog(g, s):
    return cv2.GaussianBlur(g, (0, 0), s) - cv2.GaussianBlur(g, (0, 0), 4 * s)


def feature(g, k, dark, s=1.5):
    """0: size of the edges; 1: fine structure, with the bright field turned to negative"""
    return edges(g, s) if k == 0 else dog(np.sqrt(g), s) if dark else -dog(g, s)


def subpixel(c, k):
    y, x = k
    dx = dy = 0.
    if 0 < x < c.shape[1] - 1:
        a, b, d = c[y, x - 1:x + 2]
        dx = (a - d) / (2 * (a - 2 * b + d) - 1e-12)
    if 0 < y < c.shape[0] - 1:
        a, b, d = c[y - 1:y + 2, x]
        dy = (a - d) / (2 * (a - 2 * b + d) - 1e-12)
    return x + dx, y + dy


def match(fa, fb, pad):
    """shift of fb against fa, height of the best and of the second peak"""
    c = np.nan_to_num(cv2.matchTemplate(fb, fa, cv2.TM_CCOEFF_NORMED), nan=-1, posinf=-1, neginf=-1)
    k = np.unravel_index(c.argmax(), c.shape)
    x, y = subpixel(c, k)
    m = c.copy()
    m[max(0, k[0] - 6):k[0] + 7, max(0, k[1] - 6):k[1] + 7] = -1
    return x - pad, y - pad, float(c[k]), float(m.max())


def shift(b, d, T, x, y, level, w, pad):
    f = 1 << level
    X, Y = int(round(x / f)) - w // 2, int(round(y / f)) - w // 2
    A = gray(read(jp2(b), X, Y, w, w, level, 255))
    B = gray(warped(jp2(d), T, X - pad, Y - pad, w + 2 * pad, w + 2 * pad, level))
    r = []
    for k in (0, 1):
        u = match(feature(A, k, False), feature(B, k, True), pad)
        r += [u[0] * f, u[1] * f, u[2], u[3]]
    return (np.array([X, Y]) + (w - 1) / 2) * f, r


def job(a):
    """center x, y, then for both features: shift x, shift y, peak, second peak"""
    b, d, T, x, y, level = a
    T = np.array(T)
    if level == 4:
        p, r = shift(b, d, T, x, y, 4, 256, 96)
        return [*p, *r]
    p, r = shift(b, d, T, x, y, 2, 256, 40)
    k = 0 if r[2] - r[3] > r[6] - r[7] else 1
    u = np.array(r[4 * k:4 * k + 2])
    T2 = T.copy()
    T2[:, 2] += T[:, :2] @ u
    p, r = shift(b, d, T2, x, y, 0, 512, 14)
    r = np.array(r)
    r[[0, 4]] += u[0]
    r[[1, 5]] += u[1]
    return [*p, *r]


def pair(ex, b, d, T, step, nmax=4000, seed=0):
    jp2(b), jp2(d)
    m = tissue(b)
    rng = np.random.default_rng(seed)
    T = np.array(T)
    mirror = np.linalg.det(T[:, :2]) < 0
    c = np.argwhere(m > 0)[:, ::-1] * 64
    for _ in range(2):   # two rounds at level 4
        P0 = c[rng.choice(len(c), min(200, len(c)), replace=False)]
        r = np.array(list(ex.map(job, [(b, d, T.tolist(), int(x), int(y), 4) for x, y in P0], chunksize=4)))
        k = (r[:, 4] - r[:, 5] < r[:, 8] - r[:, 9]).astype(int)
        i = np.arange(len(r))
        P, Q = r[:, :2], app(T, r[:, :2] + np.c_[r[i, 2 + 4 * k], r[i, 3 + 4 * k]])
        ok = (r[i, 4 + 4 * k] - r[i, 5 + 4 * k] > .12) & (np.linalg.norm(r[:, 2:4] - r[:, 6:8], axis=1) < 48)
        if ok.sum() < 8:
            raise RuntimeError(f'level 4: only {ok.sum()} windows matched')
        P, Q = P[ok], Q[ok]
        best = None
        for _ in range(400):
            s = rng.choice(len(P), 2, replace=False)
            t = fit(P[s], Q[s], 'known scale', mirror)
            n = (np.linalg.norm(app(t, P) - Q, axis=1) < 48).sum()
            if best is None or n > best[0]:
                best = (n, t)
        for _ in range(5):
            w = np.linalg.norm(app(best[1], P) - Q, axis=1) < 48
            best = (w.sum(), fit(P[w], Q[w], 'known scale', mirror))
        T = best[1]
    grid, st = [], step / 64
    for yy in np.arange(st / 2, m.shape[0], st):
        for xx in np.arange(st / 2, m.shape[1], st):
            if m[max(0, int(yy) - 4):int(yy) + 4, max(0, int(xx) - 4):int(xx) + 4].mean() > .6:
                grid.append((int(xx * 64), int(yy * 64)))
    if len(grid) > nmax:
        grid = [grid[i] for i in sorted(rng.choice(len(grid), nmax, replace=False))]
    r = np.array(list(ex.map(job, [(b, d, T.tolist(), x, y, 0) for x, y in grid], chunksize=8)))
    os.makedirs(OUT + '/dense', exist_ok=True)
    np.savez_compressed(f'{OUT}/dense/{b}__{d}.npz', r=r, T=T)
    return f'{b} {d} windows {len(r)} level 4 {best[0]}/{len(P)}'


if __name__ == '__main__':
    todo = [a.split(':') for a in sys.argv[2:]] or [os.path.basename(f)[:-5].split('__') for f in sorted(glob.glob(OUT + '/coarse/*.json'))]
    with ProcessPoolExecutor(int(sys.argv[1]), mp_context=mp.get_context('fork')) as ex:
        for b, d in todo:
            t = time.time()
            try:
                step = 768 if int(b[1:3]) >= 73 else 1536
                print(pair(ex, b, d, json.load(open(f'{OUT}/coarse/{b}__{d}.json'))['T'], step), round(time.time() - t), 's', flush=True)
            except Exception as e:
                print('ERROR', b, d, repr(e), flush=True)
