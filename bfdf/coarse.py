"""Step 1: whole-slide start for every pair at 1/64. Tries 8 orientations and small angles on edge pictures, which do not depend on the sign of the contrast.
python coarse.py [workers]  ->  out/coarse/<bright>__<dark>.json"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from common import OUT, S0, edges, gray, slides, small


def features(n):
    g = gray(small(n))
    dark = n.endswith('DF')
    f = edges(np.sqrt(g + 1) * (3 if dark else 1), 1.)
    f[(g < 1) if dark else (g >= 253)] = 0
    f = cv2.GaussianBlur(np.minimum(f, np.percentile(f, 99)), (0, 0), 1.5)
    f[:3] = f[-3:] = 0
    f[:, :3] = f[:, -3:] = 0
    return f


def rot(deg):
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    return np.array([[c, -s], [s, c]])


ORIENT = {(m, k * 90): np.round(rot(k * 90)) @ np.diag([m, 1.]) for m in (1, -1) for k in range(4)}


def score(fb, fd, A, mask):
    """best shift for the linear part A, normalized correlation over the bright-field tissue, by FFT"""
    h, w = fb.shape
    c = np.array([[0, 0], [w, 0], [0, h], [w, h]], float) @ A.T
    o = -np.floor(c.min(0))
    W, H = (int(v) for v in np.ceil(c.max(0) + o).astype(int) + 1)
    M = np.c_[A, o]
    t = cv2.warpAffine(fb, M, (W, H), flags=cv2.INTER_LINEAR)
    m = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_NEAREST)
    n = [cv2.getOptimalDFTSize(int(a + b)) for a, b in zip(t.shape, fd.shape)]
    F, G = (lambda a: np.fft.rfft2(a, n)), (lambda a: np.fft.irfft2(a, n))
    t = (t - t[m > 0].mean()) * m
    Fd, Fm, Ft, s = F(fd), np.conj(F(m)), np.conj(F(t)), m.sum()
    mean = G(Fd * Fm) / s
    var = np.maximum(G(F(fd ** 2) * Fm) / s - mean ** 2, 0)
    r = G(Fd * Ft) / s / np.sqrt(var + .02 * fd.var()) / np.sqrt((t ** 2).sum() / s)
    k = np.unravel_index(r.argmax(), r.shape)
    y, x = [a - q if a > q - tt else a for a, q, tt in zip(k, n, t.shape)]
    return float(r.max()), np.array([x, y]) + o


def coarse(b, d, angles, orientations=None):
    fb, fd = features(b), features(d)
    g = cv2.blur(gray(small(b)), (5, 5))
    mask = (g < np.percentile(g[g < 253], 90) - 6).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8)).astype(np.float32)
    L = []
    for q in orientations or ORIENT:
        for a in angles:
            A = S0 * rot(a) @ ORIENT[q]
            L.append((*score(fb, fd, A, mask), q, float(a), A))
    L.sort(key=lambda r: -r[0])
    best = L[0]
    other = max((r[0] for r in L if r[2] != best[2]), default=0)
    for step in (.5, .2, .08):
        for a in np.arange(-3, 4) * step + best[3]:
            A = S0 * rot(a) @ ORIENT[best[2]]
            r = (*score(fb, fd, A, mask), best[2], float(a), A)
            if r[0] > best[0]:
                best = r
    return dict(bf=b, df=d, peak=best[0], second_orientation=other, mirror=best[2][0] < 0, quarter_turn=best[2][1], angle=best[3], T=np.c_[best[4], best[1] * 64].tolist())


def job(a):
    return coarse(*a)


def pairs():
    """candidates; loose pieces (73, 74) are tried on every dark-field image of loose pieces"""
    B, D = slides()
    J = []
    for b in B:
        n = int(b[1:3])
        if n >= 73:
            turned = b in ('s73a', 's73e', 's73f', 's73i', 's73o')   # these files carry no metadata and may be turned
            ang = np.arange(-45, 45, 1.5) if turned else np.arange(-6, 6.1, 1)
            J += [(b, d, ang) for d in D if int(d[1:3]) >= 73]
        elif b == 's64n':
            J.append((b, 's64nDF', np.arange(-2, 2.01, .2), [(1, 0)]))   # long and narrow: needs small angle steps
        else:
            d = 's24nDF' if b == 's23n' else f's{n:02d}nDF'              # the file named 23 shows section 24
            if d in D:
                J.append((b, d, (-2, -1, 0, 1, 2)))
    return J


if __name__ == '__main__':
    os.makedirs(OUT + '/coarse', exist_ok=True)
    J, best = pairs(), {}
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as ex:
        for r in ex.map(job, J):
            if r['bf'] not in best or r['peak'] > best[r['bf']]['peak']:
                best[r['bf']] = r
    for b, r in sorted(best.items()):
        json.dump(r, open(f"{OUT}/coarse/{b}__{r['df']}.json", 'w'))
        print(b, r['df'], round(r['peak'], 3), 'next orientation', round(r['second_orientation'], 3), 'mirror' if r['mirror'] else '-', r['quarter_turn'], round(r['angle'], 2))
