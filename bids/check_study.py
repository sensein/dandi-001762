"""Checks a finished study and writes its checksum lists. Every file is read once, so use many cores.

    check_study.py STUDY NAMES CHECKS [--private FILE] [--packed]
    NAMES    table of make_bids.py --names; CHECKS  output folder; FILE  more regular expressions, one per line, that must not be found
    --packed  the study was written by repack.py: its shards are not those of the conversion, so repack.py --check compares them

Opens every image and region map (needs the package in convert/codec), compares shape, pixel size and the SHA-256 of the conversion check in $STACK_DIR/omezarr/checks,
looks for paths and e-mail addresses, and writes sha256sums.txt and zarr_checksums.tsv.
"""
import argparse, collections, csv, glob, gzip, hashlib, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from make_bids import SUB, TABLES, UM_BF, UM_DF
LONG = [rb'/home/', rb'/scratch', rb'/dev/shm']; TEXT = [rb'/tmp/', rb'[A-Z]:\\', rb'[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}']      # short patterns turn up by chance in compressed pixels


def read(a):
    p, rel, more = a; b = open(p, 'rb').read(); pixels = '/c/' in rel; longs = re.compile(b'|'.join(LONG + more)); texts = re.compile(b'|'.join(LONG + TEXT + more)); part = b
    if p.endswith('.gz'): part = gzip.decompress(b)[:352] + b[:300]; hit = texts.findall(part) + [b'file name in gzip'] * bool(b[3] & 8)
    else: hit = (longs if pixels else texts).findall(b)
    return rel, len(b), hashlib.sha256(b).hexdigest(), hashlib.md5(b).hexdigest(), sorted({h.decode('latin1') for h in hit})


def image(a):
    root, new, w, h, um, old = a; import zarr; import zarr_jpegxl  # noqa: F401
    g = zarr.open_group(f'{root}/{new}', mode='r'); o = g.attrs['ome']['multiscales'][0]; side = json.load(open(f'{root}/{new[:-9]}.json')); e = []; empty = 0 if new.endswith('DF.ome.zarr') else 255
    if o['name'] != os.path.basename(new)[:-9] or side['SourceFile'] != old or side['PixelSize'] != [um, um]: e.append('name, source or pixel size')
    if sorted(g.array_keys()) != [d['path'] for d in o['datasets']]: e.append('levels')
    for i, d in enumerate(o['datasets']):
        z = g[d['path']]; s = d['coordinateTransformations'][0]['scale']
        if z.shape != (3, -(-h >> i), -(-w >> i)) or s[0] != 1 or any(abs(v - um * 2**i) > 1e-9 for v in s[1:]): e.append(f'level {i}')
    v = abs(z[:].astype(float) - empty).mean(0); y, x = divmod(int(v.argmax()), v.shape[1]); y, x = max(0, min(y << i, h - 256)), max(0, min(x << i, w - 256))
    if not v.any() or (g['0'][:, y:y+256, x:x+256] == empty).all(): e.append('empty')
    return new, e


def regions(a):
    root, p = a; import zarr; g = zarr.open_group(p, mode='r')['labels']; raw = re.sub(r'_seg-.*', '', os.path.basename(p)); m = re.search(r'_acq-(BF|DF)', raw); mode = m[1] if m else 'BF'
    H, W = json.load(open(f"{root}/rawbids/{SUB}/micr/{raw.replace('_acq-' + mode, '')}_{mode}.ome.zarr/0/zarr.json"))['shape'][1:]
    return os.path.basename(p), [k for k in g.group_keys() if g[k]['0'].shape != (-(-H // 32), -(-W // 32)) or not g[k]['0'][:].any()]


if __name__ == '__main__':
    A = argparse.ArgumentParser(); A.add_argument('study'); A.add_argument('names'); A.add_argument('checks'); A.add_argument('--private'); A.add_argument('--packed', action='store_true'); A.add_argument('--tables', default=TABLES); a = A.parse_args(); S = os.path.abspath(a.study); os.makedirs(a.checks, exist_ok=True)
    rd = lambda p: list(csv.DictReader(open(p), delimiter='\t')); N = rd(a.names); I = {r['path']: r for r in rd(a.tables + '/images.tsv')}; more = [l.strip().encode() for l in open(a.private) if l.strip()] if a.private else []; bad = 0
    def say(what, wrong):
        global bad; wrong = list(wrong); bad += len(wrong); print(f'{what}: {len(wrong)} problems', *wrong[:5], flush=True)
    say(f'names, {len(N)} images', {os.path.relpath(p, S) for p in glob.glob(f'{S}/rawbids/{SUB}/micr/*.ome.zarr')} ^ {r['new_path'] for r in N}); say('symbolic links or dandiset.yaml', [p for p in glob.glob(S + '/**', recursive=True) if os.path.islink(p) or p.endswith('dandiset.yaml')])
    F = [os.path.join(d, f) for d, _, ff in os.walk(S) for f in ff]; F.sort(key=os.path.getsize, reverse=True)
    with ProcessPoolExecutor(int(os.environ.get('SLURM_CPUS_PER_TASK', 8))) as ex:
        R = list(ex.map(image, [(S, r['new_path'], int(I[r['old_name']]['width_px']), int(I[r['old_name']]['height_px']), UM_DF if r['mode'] == 'DF' else UM_BF, r['old_name']) for r in N])); say(f'images opened, {len(R)}', [r for r in R if r[1]])
        L = list(ex.map(regions, [(S, p) for p in glob.glob(f'{S}/derivatives/atlas/{SUB}/micr/*.ome.zarr')])); say(f'region maps opened, {len(L)}', [r for r in L if r[1]])
        H = sorted(ex.map(read, [(p, os.path.relpath(p, S), more) for p in F], chunksize=8))
    say(f'private strings in {len(H)} files', [(h[0], h[4]) for h in H if h[4]]); sha = {h[0]: h[2] for h in H}; n = 0; wrong = []
    for r in N if not a.packed else []:
        for f, s in json.load(open(f"{os.environ['STACK_DIR']}/omezarr/checks/{os.path.basename(r['old_name'])[:-4]}.json"))['sha256'].items():
            if f != 'zarr.json': n += 1; wrong += [] if sha.get(f"{r['new_path']}/{f}") == s else [(r['new_path'], f)]
    say(f'files against the conversion check, {n}', wrong) if not a.packed else print('files against the conversion check: not done, see --packed')
    from zarr_checksum.tree import ZarrChecksumTree
    Z = collections.defaultdict(list); T = collections.OrderedDict()
    for h in H:
        z, _, f = h[0].partition('.ome.zarr/'); item = z + '.ome.zarr' if f else h[0]; k = ('/'.join(h[0].split('/')[:2]) if h[0].startswith('derivatives/') else h[0].split('/')[0] if '/' in h[0] else 'top folder'); t = T.setdefault(k, [set(), 0, 0]); t[0].add(item); t[1] += 1; t[2] += h[1]
        if f: Z[item].append((f, h[1], h[3]))
    with open(a.checks + '/zarr_checksums.tsv', 'w') as o:
        o.write('path\tdandi_zarr_checksum\tfiles\tbytes\n')
        for z in sorted(Z):
            t = ZarrChecksumTree(); [t.add_leaf(Path(f), size=s, digest=d) for f, s, d in Z[z]]; o.write(f'{z}\t{t.process().digest}\t{len(Z[z])}\t{sum(x[1] for x in Z[z])}\n')
    open(a.checks + '/sha256sums.txt', 'w').write(''.join(f'{h[2]}  {h[0]}\n' for h in H))
    [print(f'{k}: {len(v[0])} items, {v[1]} files, {v[2]} bytes') for k, v in T.items()]; print(f'all: {sum(len(v[0]) for v in T.values())} items, {len(H)} files, {sum(h[1] for h in H)} bytes'); print('No problem found.' if not bad else f'{bad} problems'); sys.exit(bad > 0)
