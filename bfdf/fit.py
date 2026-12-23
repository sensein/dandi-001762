"""Step 3: one transform per pair from the measured windows, with the error on windows that were not used for the fit.
python fit.py [workers]  ->  out/fit.json, out/parts/*.png"""
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.spatial import cKDTree

from common import OUT, S0, UM_DF, app, fit, tissue

KINDS = ('known scale', 'rigid', 'similarity', 'affine')
GOOD_P90 = 5      # pixels: 'good' = 90 % of the held-out windows are at least this close
FAR = 15          # pixels: windows further away belong to a displaced block
# Dark field 16: the scanner put the block at the top right 116 px too low (seam at dark-field row 11905 at x = 50790, 11871 at x = 76741).
# Bright-field area x > 48800, y < 11980. Windows in it do not take part.
FAULT = {'s16n': dict(x_above=48800, y_below=11980)}


def load(k):
    """matched windows: both features agree within 1.5 px, clear peaks, and the shift agrees with the neighbors"""
    z = np.load(f'{OUT}/dense/{k}.npz')
    r, T = z['r'], z['T']
    clear = np.maximum(r[:, 4] - r[:, 5], r[:, 8] - r[:, 9]) > .12
    ok = (np.linalg.norm(r[:, 2:4] - r[:, 6:8], axis=1) < 1.5) & clear & (np.minimum(r[:, 4], r[:, 8]) > .12)
    P, u = r[ok, :2], (r[ok, 2:4] + r[ok, 6:8]) / 2
    _, i = cKDTree(P).query(P, k=min(9, len(P)))
    same = np.linalg.norm(u - np.median(u[i], axis=1), axis=1) < 4
    return P[same], app(T, P[same] + u[same]), len(r), int(ok.sum()), T


def labels(b, close):
    """connected tissue parts at 1/64; gaps smaller than `close` mask pixels (28 um each) are bridged"""
    m = cv2.morphologyEx(tissue(b), cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    return cv2.connectedComponents(m)[1]


def at(L, P):
    j = (P / 64).round().astype(int)
    return L[np.clip(j[:, 1], 0, L.shape[0] - 1), np.clip(j[:, 0], 0, L.shape[1] - 1)]


def robust(P, Q, kind, mirror=False, tol=8):
    """least squares; windows further than 3 times the median error (at least tol px) are left out, repeated until stable"""
    first = 'affine' if len(P) > 30 else 'similarity'
    T, w = fit(P, Q, first), np.ones(len(P), bool)
    for n_iter in range(40):
        r = np.linalg.norm(app(T, P) - Q, axis=1)
        n = r < max(3 * np.median(r[w]), tol)
        if (n == w).all() and n_iter:
            break
        w = n
        T = fit(P[w], Q[w], 'affine')
    return fit(P[w], Q[w], kind, mirror)


def held_out(P, Q, kind, lab=None, mirror=False):
    """checkerboard of blocks (a sixth of the tissue, at most 12288 px = 5.4 mm); each color is judged by the fit on the other"""
    lab = np.zeros(len(P), int) if lab is None else lab
    block = np.clip(np.ptp(P, axis=0).max() / 6, 2304, 12288)
    c = ((P // block).sum(1) % 2).astype(int)
    if min(np.bincount(c[lab == v], minlength=2).min() for v in np.unique(lab)) < 12:
        c = ((P // 2304).sum(1) % 2).astype(int)
    e = np.full((len(P), 2), np.nan)
    for v in np.unique(lab):
        for k in (0, 1):
            a, b = (lab == v) & (c != k), (lab == v) & (c == k)
            e[b] = Q[b] - app(robust(P[a], Q[a], kind, mirror), P[b])
    return e


def stats(e):
    n = np.linalg.norm(e, axis=1)
    s = dict(median_px=np.median(n), p90_px=np.percentile(n, 90), max_px=n.max())
    return {**{k: round(float(v), 2) for k, v in s.items()}, 'median_um': round(float(np.median(n)) * UM_DF, 2), 'p90_um': round(float(np.percentile(n, 90)) * UM_DF, 2)}


def one(k):
    b, d = k.split('__')
    P, Q, measured, matched, T0 = load(k)
    mirror = bool(np.linalg.det(T0[:, :2]) < 0)
    neighbors = 0
    fault = None
    if b in FAULT:
        w = (P[:, 0] > FAULT[b]['x_above'] - 256) & (P[:, 1] < FAULT[b]['y_below'] + 256)   # half a window
        fP, fQ, P, Q = P[w], Q[w], P[~w], Q[~w]
    loose = int(b[1:3]) >= 73
    if loose:   # neighboring pieces can show at the edge of the picture; they move on their own
        L = at(labels(b, 13), P)
        w = L == np.bincount(L)[1:].argmax() + 1
        neighbors, P, Q = int((~w).sum()), P[w], Q[w]
    E = {q: held_out(P, Q, q, mirror=mirror) for q in KINDS}
    S = {q: stats(E[q]) for q in KINDS}
    kind = next(q for q in KINDS if S[q]['median_px'] <= S['affine']['median_px'] + .25 and S[q]['p90_px'] <= S['affine']['p90_px'] + .5)
    T = robust(P, Q, kind, mirror)
    if b in FAULT:
        fault = dict(**FAULT[b], shift_px=np.median(fQ - app(T, fP), axis=0).round(1).tolist(), windows=len(fP))
    far = float((np.linalg.norm(Q - app(T, P), axis=1) > FAR).mean())
    rows = [dict(part='whole', kind=kind, bf_to_df_px=T.tolist(), error=S[kind], windows=len(P))]
    now, chosen = S[kind], None
    for close in () if loose else (13, 5, 1):   # one transform per separate tissue part, if that is clearly better
        L = labels(b, close)
        l = at(L, P)
        n = np.bincount(l)
        big = [v for v in range(1, len(n)) if n[v] >= max(40, .08 * len(P))]
        if len(big) < 2 or (chosen and len(big) <= len(chosen[1])):
            continue
        lab = np.where(np.isin(l, big), l, 0)
        i = lab == 0
        if i.any():
            lab[i] = lab[~i][cKDTree(P[~i]).query(P[i])[1]]
        e = held_out(P, Q, 'affine', lab)
        s = stats(e)
        if s['median_px'] < now['median_px'] - .5 or s['p90_px'] < now['p90_px'] - 1:
            now, chosen = s, (lab, sorted(big, key=lambda v: np.median(P[lab == v, 0])), e, L)
    if chosen:
        lab, big, e, L = chosen
        M = np.zeros(L.shape, np.uint8)
        for j, v in enumerate(big):
            w = lab == v
            M[L == v] = j + 1
            rows.append(dict(part=('image-left', 'image-right')[j] if len(big) == 2 else f'part-{j + 1}', kind='affine', bf_to_df_px=robust(P[w], Q[w], 'affine').tolist(), error=stats(e[w]), windows=int(w.sum()), mask_value=j + 1))
        os.makedirs(OUT + '/parts', exist_ok=True)
        cv2.imwrite(f'{OUT}/parts/{b}.png', M)
    for i, q in enumerate(rows):
        q['good'] = bool(q['error']['p90_px'] <= GOOD_P90 and q['windows'] >= 40 and (i > 0 or far < .02))
    _, i = cKDTree(P).query(P, k=min(9, len(P)))
    full = Q - app(robust(P, Q, 'affine'), P)
    sv = np.linalg.svd(robust(P, Q, 'affine')[:, :2] / S0)
    verdict = 'good' if rows[0]['good'] else 'good by parts' if len(rows) > 1 and all(q['good'] for q in rows[1:]) else 'check'
    if verdict == 'good':
        quality = 'good outside the scan fault' if fault else 'good'
    elif len(rows) == 3 and [q['good'] for q in rows[1:]] in ([True, False], [False, True]):
        quality = 'left half of the image only' if rows[1]['good'] else 'right half of the image only'
    else:
        quality = 'good by halves' if verdict == 'good by parts' else 'less exact'
    return dict(bf=b, df=d, verdict=verdict, quality=quality, scan_fault=fault, rows=rows, windows_measured=measured, windows_matched=matched, windows_on_neighboring_pieces=neighbors, share_far=round(far, 4), error_by_kind=S,
                error_if_local_step=stats(full - np.median(full[i[:, 1:]], axis=1)), stretch=[round(float(v) - 1, 6) for v in sv[1]])


if __name__ == '__main__':
    K = sorted(os.path.basename(f)[:-4] for f in glob.glob(OUT + '/dense/*.npz'))
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as ex:
        R = list(ex.map(one, K))
    json.dump(R, open(OUT + '/fit.json', 'w'), indent=1)
    for r in R:
        for q in r['rows']:
            print(r['bf'], r['df'], q['part'], q['kind'], 'good' if q['good'] else 'not good', q['error']['median_px'], q['error']['p90_px'], q['windows'])
    V = [r['quality'] for r in R]
    print({v: V.count(v) for v in sorted(set(V))})
