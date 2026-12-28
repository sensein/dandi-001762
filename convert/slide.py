"""One slide, .jp2 -> OME-Zarr 0.5 with JPEG XL, then a full check. Restart-safe: shards are written to a temporary name and moved, and
a restart keeps the shards whose index is intact; the store gets its final name only after every check has run.

    slide.py <row number of info/manifest.tsv, from 0> --settings ../settings/001762.json

Pixel sizes come from the settings file; the quality per series is below. Results in omezarr/checks/<name>.json.

The environment variable STACK_DIR names the folder with original/, info/ and omezarr/. opj_decompress must be on the PATH.
"""
import argparse, csv, hashlib, json, math, os, re, struct, subprocess, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import google_crc32c, numpy as np, imagecodecs as ic
from concurrent.futures import ProcessPoolExecutor
from j2kinfo import info
from settings import load, pixel_size

B = os.path.join(os.path.abspath(os.environ['STACK_DIR']), '')
OUT = B + 'omezarr/'
OPJ = 'opj_decompress'
C, S, EFFORT = 512, 8192, 7
MISSING = 2**64 - 1
_J = {}


def reader(src, wt):
    """(kind, object): exact OpenJPEG windows for tiles it can set up cheaply, the precinct decoder for the huge ones."""
    if src not in _J:
        i = info(src)
        if wt: _J[src] = ('whole', None)
        elif i['tile'][0] * i['tile'][1] <= 1.2e9:
            from jp2window import JP2; _J[src] = ('openjpeg', JP2(src))
        else:
            from fastwin import Fast; _J[src] = ('precinct', Fast(src))
    return _J[src]


def area(src, x, y, w, h, l):
    """window at level l of a file without packet lengths, by OpenJPEG on the whole file"""
    f = 1 << l; i = info(src); d = tempfile.mkdtemp(dir='/dev/shm'); o = d + '/a.ppm'
    subprocess.run([OPJ, '-i', src, '-o', o, '-d', f'{x*f},{y*f},{min(i["W"],(x+w)*f)},{min(i["H"],(y+h)*f)}', '-threads', '8'] + (['-r', str(l)] if l else []), capture_output=True, check=True)
    b = open(o, 'rb').read(); os.remove(o); os.rmdir(d); m = re.match(rb'P6\s+(?:#[^\n]*\n)?\s*(\d+)\s+(\d+)\s+255\s', b)
    return np.frombuffer(b, np.uint8, offset=m.end()).reshape(int(m[2]), int(m[1]), 3)


def window(src, wt, x, y, w, h, l):
    kind, J = reader(src, wt)
    if kind == 'whole': return area(src, x, y, w, h, l)
    if kind == 'openjpeg': return J.read(x, y, w, h, l)
    out = np.zeros((h, w, 3), np.uint8); N = 2048
    for ty in range(J.ny):
        for tx in range(J.nx):
            t = ty * J.nx + tx; b = [-(-v >> l) for v in J.tilebox(t)]
            for yy in range(y, y + h, N):
                for xx in range(x, x + w, N):
                    q = (max(xx, b[0]), max(yy, b[1]), min(xx + N, x + w, b[2]), min(yy + N, y + h, b[3]))
                    if q[2] > q[0] and q[3] > q[1]: out[q[1]-y:q[3]-y, q[0]-x:q[2]-x] = J.win(t, q, J.L - l)
    return out


def read_shard(path):
    """list of k*k chunks (None: empty); raises when the index or a range is damaged"""
    k = (S // C)**2; b = open(path, 'rb').read(); h = b[:k * 16]
    assert struct.unpack('<I', b[k*16:k*16+4])[0] == google_crc32c.value(h), 'index checksum'
    ix = np.frombuffer(h, '<u8').reshape(k, 2); out = []
    for o, n in ix:
        assert (o == MISSING and n == MISSING) or int(o) + int(n) <= len(b), 'range'
        out.append(None if o == MISSING else b[int(o):int(o) + int(n)])
    return b, out


def morton(k):
    return sorted(range(k * k), key=lambda i: sum((((i // k) >> b & 1) << (2*b + 1)) | (((i % k) >> b & 1) << (2*b)) for b in range(8)))


def write_job(a):
    src, wt, tmp, l, sy, sx, H, W, d, fill = a; p = f'{tmp}/{l}/c/0/{sy}/{sx}'
    if os.path.exists(p):
        try: read_shard(p); return 0
        except Exception: os.remove(p)
    if os.path.exists(p + '.empty'): return 0
    y, x = sy * S, sx * S; h, w = min(S, H - y), min(S, W - x); img = window(src, wt, x, y, w, h, l); assert img.shape == (h, w, 3), (img.shape, h, w)
    k = S // C; ch = [None] * (k * k)
    for i in range(k * k):
        yy, xx = i // k * C, i % k * C
        if yy >= h or xx >= w: continue
        c = np.full((C, C, 3), fill, np.uint8); part = img[yy:yy+C, xx:xx+C]; c[:part.shape[0], :part.shape[1]] = part
        if (c != fill).any(): ch[i] = bytes(ic.jpegxl_encode(c, distance=d, effort=EFFORT, usecontainer=False))
    ix = np.full((k*k, 2), MISSING, '<u8'); body = []; o = k*k*16 + 4
    for i in morton(k):
        if ch[i] is not None: ix[i] = (o, len(ch[i])); body.append(ch[i]); o += len(ch[i])
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if not body: open(p + '.empty', 'w').close(); return 1
    x_ = ix.tobytes(); t = f'{p}.part{os.getpid()}'
    with open(t, 'wb') as f: f.write(x_ + struct.pack('<I', google_crc32c.value(x_)) + b''.join(body)); f.flush(); os.fsync(f.fileno())
    os.replace(t, p); return 1


def check_job(a):
    """decode every chunk of a shard; sha256 of the file"""
    root, rel = a; b, ch = read_shard(f'{root}/{rel}'); n = 0
    for c in ch:
        if c is not None:
            v = ic.jpegxl_decode(c, keeporientation=True); assert v.shape == (C, C, 3) and v.dtype == np.uint8; n += 1
    return rel, hashlib.sha256(b).hexdigest(), len(b), n


def compare_job(a):
    """a region of the store, read with zarr-python and the codec package, against the .jp2 decoded by OpenJPEG"""
    root, src, wt, l, y, x, exact = a
    import zarr, zarr_jpegxl; from quality import s2, psnr, Y, sharp
    z = zarr.open_array(f'{root}/{l}', mode='r'); h, w = min(C, z.shape[1] - y), min(C, z.shape[2] - x); s = z[:, y:y+h, x:x+w].transpose(1, 2, 0)
    if exact and not wt:
        from jp2window import JP2; r = JP2(src).read(x, y, w, h, l)
    else: r = window(src, wt, x, y, w, h, l)
    e = s.astype(float) - r; g = sharp(r)
    return dict(level=l, x=x, y=y, openjpeg=bool(exact or wt), psnr=round(psnr((e**2).mean()), 2), psnr_luma=round(psnr(((e @ Y)**2).mean()), 2), ssimulacra2=round(s2(r, s), 2),
                sharpness=round(float(sharp(s) / g), 4) if g > 1e-6 else None, max_luma=round(float(np.abs(e @ Y).max()), 1), shift=round(float(np.abs(e.mean((0, 1))).max()), 3))


def main(n, say):
    os.umask(0o077); t0 = time.time(); row = list(csv.DictReader(open(B + 'info/manifest.tsv'), delimiter='\t'))[n]; rel = row['path']; src = B + 'original/' + rel
    series, base = rel.split('/')[0], os.path.basename(rel)[:-4]; dst = f'{OUT}{series}/{base}.ome.zarr'; tmp = f'{OUT}.work/{base}.ome.zarr'; rep = f'{OUT}checks/{base}.json'
    if os.path.exists(dst) and os.path.exists(rep): print(base, 'is done'); return
    assert os.path.getsize(src) == int(row['size']); i = info(src); wt = i['wt']; dark = base.endswith('DF'); fill = 0 if dark else 255; W, H = i['W'], i['H']
    d = 0.3 if wt else 0.35 if dark else 0.55
    with open(src, 'rb') as f: um, why = pixel_size(f.read(i['cs'][0]).decode('latin1'), base, dark, say)
    known = why is None
    os.makedirs(tmp, exist_ok=True); [os.makedirs(OUT + q, exist_ok=True) for q in ('checks', series)]
    conf = dict(lossless=False, distance=d, effort=EFFORT, decodingspeed=0, photometric='rgb', primaries='srgb', transfer='srgb', bitspersample=8, usecontainer=False)
    ds, T, shapes = [], [], []; l = 0
    while True:
        h, w = -(-H >> l), -(-W >> l); shapes.append([3, h, w]); os.makedirs(f'{tmp}/{l}', exist_ok=True)
        json.dump(dict(zarr_format=3, node_type='array', shape=[3, h, w], data_type='uint8', chunk_grid=dict(name='regular', configuration=dict(chunk_shape=[3, S, S])),
                       chunk_key_encoding=dict(name='default', configuration=dict(separator='/')), fill_value=fill,
                       codecs=[dict(name='sharding_indexed', configuration=dict(chunk_shape=[3, C, C], codecs=[dict(name='transpose', configuration=dict(order=[1, 2, 0])), dict(name='jpegxl', configuration=conf)],
                                    index_codecs=[dict(name='bytes', configuration=dict(endian='little')), dict(name='crc32c')], index_location='start'))],
                       attributes={}, dimension_names=['c', 'y', 'x'], storage_transformers=[]), open(f'{tmp}/{l}/zarr.json', 'w'), indent=1)
        ds.append(dict(path=str(l), coordinateTransformations=[dict(type='scale', scale=[1.0, um * 2**l, um * 2**l])])); T += [(src, wt, tmp, l, y, x, h, w, d, fill) for y in range(-(-h // S)) for x in range(-(-w // S))]
        if max(h, w) <= C or l == i['L']: break
        l += 1
    note = dict(source=dict(format='JPEG 2000', compression='5/3 reversible wavelet, lossless' if wt else '9/7 wavelet, lossy, about 20:1', sha256=row['sha256']),
                encoding=f'JPEG XL (libjxl through imagecodecs {ic.__version__}), distance {d}, effort {EFFORT}, at every level', levels='from the wavelet resolutions of the source; pixel 0 of each level has its center at pixel 0 of level 0',
                pixel_size='from the source file' if known else 'ASSUMED: the source file has no pixel size; ' + why)
    json.dump(dict(zarr_format=3, node_type='group', attributes=dict(ome=dict(version='0.5', multiscales=[dict(name='slide', axes=[dict(name='c', type='channel'), dict(name='y', type='space', unit='micrometer'), dict(name='x', type='space', unit='micrometer')], datasets=ds, type='wavelet low-pass')],
              omero=dict(channels=[dict(label=k, color=v, active=True, window=dict(start=0, end=255, min=0, max=255)) for k, v in (('red', 'FF0000'), ('green', '00FF00'), ('blue', '0000FF'))])), conversion=note, pixel_size_assumed=not known)), open(tmp + '/zarr.json', 'w'), indent=1)
    nw = int(os.environ.get('SLURM_CPUS_PER_TASK', 4)); T.sort(key=lambda t: (t[3], t[4], t[5]))
    with ProcessPoolExecutor(3 if wt else nw) as ex: new = sum(ex.map(write_job, T))
    t1 = time.time()
    for p, _, F in os.walk(tmp):
        for f in F:
            if f.endswith('.empty') or '.part' in f: os.remove(os.path.join(p, f))
    for p, D, F in os.walk(tmp, topdown=False):
        if not D and not F: os.rmdir(p)
    files = sorted(os.path.relpath(os.path.join(p, f), tmp) for p, _, F in os.walk(tmp) for f in F)
    with ProcessPoolExecutor(nw) as ex: R = list(ex.map(check_job, [(tmp, f) for f in files if not f.endswith('zarr.json')]))
    import zarr, zarr_jpegxl; g = zarr.open_group(tmp, mode='r'); assert [list(g[str(k)].shape) for k in range(l + 1)] == shapes == [[3, -(-H >> k), -(-W >> k)] for k in range(l + 1)]
    # tissue by threshold on a small level, then random regions: 12 at full size, 4 at 1/8
    from skimage.filters import threshold_otsu; from scipy import ndimage as nd
    m = min(5, l); th = g[str(m)][:].astype(float).mean(0); bg = (th <= 1) if dark else (th >= 250); sm = nd.gaussian_filter(th, 2); t = threshold_otsu(sm[~bg]) if (~bg).sum() > 100 else 128; tis = ((sm > t) if dark else (sm < t)) & ~bg
    rng = np.random.default_rng(n); Q = []
    for lev, cnt in ((0, 12), (min(3, l), 4)):
        q = C >> (m - lev) if m >= lev else C; cy, cx = th.shape[0] // q, th.shape[1] // q; f = [(a, b) for a in range(max(1, cy)) for b in range(max(1, cx)) if tis[a*q:a*q+q, b*q:b*q+q].mean() > .8] or [(a, b) for a in range(max(1, cy)) for b in range(max(1, cx)) if tis[a*q:a*q+q, b*q:b*q+q].mean() > .2] or [(0, 0)]
        Q += [(lev, a * C, b * C) for a, b in [f[j] for j in rng.permutation(len(f))[:cnt]]]
    big = i['tile'][0] * i['tile'][1] > 1.2e9     # OpenJPEG needs about 35 GB for such a tile: three regions one by one, the others with the precinct decoder
    jobs = [(tmp, src, wt, lev, y, x, not big or k in (0, 1, 12)) for k, (lev, y, x) in enumerate(Q)]; slow = [j for j in jobs if big and j[6]]; quick = [j for j in jobs if j not in slow]
    with ProcessPoolExecutor(4 if wt else 8) as ex: K = list(ex.map(compare_job, quick))
    K += [compare_job(j) for j in slow]
    size = sum(os.path.getsize(f'{tmp}/{f}') for f in files); full = [k for k in K if k['level'] == 0]; av = lambda A, key: round(float(np.mean([k[key] for k in A if k[key] is not None])), 3)
    sums = {r[0]: r[1] for r in R} | {f: hashlib.sha256(open(f'{tmp}/{f}', 'rb').read()).hexdigest() for f in files if f.endswith('zarr.json')}
    res = dict(source=rel, store=os.path.relpath(dst, OUT), width=W, height=H, levels=l + 1, pixel_um=um, pixel_size_assumed=not known, distance=d, decoder=reader(src, wt)[0], jp2_bytes=int(row['size']), bytes=size, ratio=round(size / int(row['size']), 4),
               files=len(files), chunks=sum(r[3] for r in R), regions=len(K), ssimulacra2=av(full, 'ssimulacra2'), ssimulacra2_min=min(k['ssimulacra2'] for k in full), psnr=av(full, 'psnr'), psnr_luma=av(full, 'psnr_luma'), sharpness=av(full, 'sharpness'), max_luma=max(k['max_luma'] for k in full), shift=max(k['shift'] for k in full),
               ssimulacra2_eighth=av([k for k in K if k['level']], 'ssimulacra2') if any(k['level'] for k in K) else None, write_s=round(t1 - t0), check_s=round(time.time() - t1), shards_written_in_last_run=new, cpus=nw, detail=K, sha256=dict(sorted(sums.items())))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(rep + '.part', 'w') as f: json.dump(res, f, indent=1)
    os.rename(tmp, dst); os.replace(rep + '.part', rep); print(json.dumps({k: v for k, v in res.items() if k not in ('detail', 'sha256')}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('row', type=int); p.add_argument('--settings', required=True, help='settings file of the dataset')
    a = p.parse_args(); main(a.row, load(a.settings))
