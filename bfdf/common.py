"""Shared parts. Points are (x, y) in full-resolution pixels; whole numbers are pixel centers and the first pixel is (0, 0).
Level k of a .jp2 keeps every 2^k-th sample, so its pixel i sits at full-resolution pixel i * 2^k."""
import csv
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'convert'))
import jp2window  # noqa: E402
from fastwin import Fast  # noqa: E402

ROOT = os.environ['STACK_DIR']
OUT = os.path.join(ROOT, 'bfdf', 'out')
UM_BF, UM_DF = .438748, .439701      # pixel sizes in the files
S0 = UM_BF / UM_DF
cv2.setNumThreads(1)

_plt = jp2window.plt_lengths
# empty tile parts carry no packet lengths
jp2window.plt_lengths = lambda b, sot, sod: _plt(b, sot, sod) if b[sot + 12:sot + 14] == b'\xff\x58' else np.zeros(0, np.int64)


def tmp():
    d = os.path.join(os.environ.get('BFDF_TMP', '/dev/shm'), f'bfdf_{os.getuid()}')
    os.makedirs(d, exist_ok=True)
    return d


def rel(n):
    """short name (s12n, s12nDF) -> path below original/"""
    return f"mr243FS_{'DF' if n.endswith('DF') else 'BF'}/mr243FS_c19_{n}.jp2"


def path(n):
    return os.path.join(OUT, 'known', n + '.jp2') if n.startswith('syn') else os.path.join(ROOT, 'original', rel(n))


def slides():
    """short names of all bright- and dark-field files"""
    rows = csv.DictReader(open(os.path.join(ROOT, 'info', 'images.tsv')), delimiter='\t')
    s = [os.path.basename(r['path'])[12:-4] for r in rows if r['path'].startswith('mr243FS_')]
    return sorted(x for x in s if not x.endswith('DF')), sorted(x for x in s if x.endswith('DF'))


def opj(n, level):
    """whole picture at one level with OpenJPEG"""
    t = os.path.join(tmp(), f'{n}_{level}_{os.getpid()}.ppm')
    subprocess.run(['opj_decompress', '-i', path(n), '-o', t, '-threads', '4'] + (['-r', str(level)] if level else []), check=True, capture_output=True)
    a = cv2.imread(t)[..., ::-1]
    os.remove(t)
    return a


def small(n):
    """the slide at 1/64, kept in out/r64"""
    f = os.path.join(OUT, 'r64', n + '.png')
    if not os.path.exists(f):
        os.makedirs(os.path.dirname(f), exist_ok=True)
        t = f'{f[:-4]}_{os.getpid()}.png'
        try:   # by windows, so that huge tiles do not fill the memory
            J = Fast(path(n))
            a = read(J, 0, 0, -(-J.W >> 6), -(-J.H >> 6), 6, 0 if n.endswith('DF') else 255)
        except AssertionError:
            a = opj(n, 6)
        cv2.imwrite(t, a[..., ::-1])
        os.replace(t, f)
    return cv2.imread(f)[..., ::-1]


class Whole:
    """For .jp2 files with a layout that Fast does not know: decoded once per level into memory, then sliced."""

    def __init__(self, n, levels=(0, 2, 4)):
        self.a = {}
        for k in levels:
            f = os.path.join(tmp(), f'{n}_{k}.npy')
            if not os.path.exists(f):
                t = f'{f[:-4]}_{os.getpid()}.npy'
                np.save(t, opj(n, k))
                os.replace(t, f)
            self.a[k] = np.load(f, mmap_mode='r')

    def read(self, x, y, w, h, k, fill):
        a = self.a[k]
        out = np.full((h, w, 3), fill, np.uint8)
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, a.shape[1]), min(y + h, a.shape[0])
        if x1 > x0 and y1 > y0:
            out[y0 - y:y1 - y, x0 - x:x1 - x] = a[y0:y1, x0:x1]
        return out


_open = {}


def jp2(n):
    if n not in _open:
        try:
            _open[n] = Fast(path(n))
        except AssertionError:
            _open[n] = Whole(n)
    return _open[n]


def read(J, x, y, w, h, k, fill):
    """window at level k; x, y, w, h in pixels of that level; outside = fill"""
    if isinstance(J, Whole):
        return J.read(x, y, w, h, k, fill)
    out = np.full((h, w, 3), fill, np.uint8)
    for t in range(J.nx * J.ny):
        box = J.tilebox(t)
        b = [-(-v >> k) for v in box]
        q = (max(x, b[0]), max(y, b[1]), min(x + w, b[2]), min(y + h, b[3]))
        if q[2] > q[0] and q[3] > q[1]:
            try:
                out[q[1] - y:q[3] - y, q[0] - x:q[2] - x] = J.win(t, q, J.L - k)
            except Exception:
                if min(box[2] - box[0], box[3] - box[1]) > 256:
                    raise   # only a last tile of 256 pixels or less may vanish at low levels
    return out


def app(T, p):
    p = np.atleast_2d(p)
    return p @ T[:, :2].T + T[:, 2]


def inv(T):
    A = np.linalg.inv(T[:, :2])
    return np.c_[A, -A @ T[:, 2]]


def warped(J, T, x, y, w, h, k, fill=0):
    """picture J on the grid of the other picture (level-k window x, y, w, h). T: other -> J, full-resolution pixels. In memory only."""
    f = 1 << k
    c = app(T, np.array([[x, y], [x + w, y], [x, y + h], [x + w, y + h]], float) * f) / f
    a = np.floor(c.min(0)).astype(int) - 3
    b = np.ceil(c.max(0)).astype(int) + 4
    im = read(J, int(a[0]), int(a[1]), int(b[0] - a[0]), int(b[1] - a[1]), k, fill)
    A = T[:, :2]
    o = A @ np.array([x, y]) + T[:, 2] / f - a
    return cv2.warpAffine(im, np.c_[A, o], (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=(fill,) * 3)


def gray(a):
    return a.astype(np.float32) @ np.array([.299, .587, .114], np.float32)


def edges(g, s):
    g = cv2.GaussianBlur(g, (0, 0), s)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def tissue(n):
    """tissue mask of a bright-field slide at 1/64"""
    g = gray(small(n))
    ok = g < 253
    h = np.histogram(g[ok], np.arange(150, 256))[0]
    glass = 150 + np.flatnonzero(h[:-1] >= .15 * h.max())[-1]
    m = (cv2.GaussianBlur(g, (0, 0), 1.5) < glass - 7).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def fit(P, Q, kind, mirror=False):
    """least squares P -> Q; 'known scale' is rotation and shift at the ratio of the pixel sizes, 'rigid' the same at scale 1"""
    if kind == 'affine':
        return np.linalg.lstsq(np.c_[P, np.ones(len(P))], Q, rcond=None)[0].T
    a, b = P.mean(0), Q.mean(0)
    U, _, V = np.linalg.svd((Q - b).T @ (P - a))
    A = U @ np.diag([1, np.sign(np.linalg.det(U @ V)) * (-1 if mirror else 1)]) @ V
    s = {'known scale': S0, 'rigid': 1}.get(kind) or np.trace(A.T @ ((Q - b).T @ (P - a))) / ((P - a) ** 2).sum()
    return np.c_[s * A, b - s * A @ a]
