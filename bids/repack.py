"""One file per level: puts all compressed chunks of a level into one shard. Nothing is decoded, no chunk changes.

    repack.py STUDY OUT [--text FOLDER] [--only REGEX]          writes a new study folder
    repack.py STUDY OUT [--text FOLDER] [--only REGEX] --check  compares every chunk of the two folders

STUDY   finished study; only read
OUT     new folder. The levels of the images in rawbids/ are new files. All other files are hard links to STUDY, so never edit a file in OUT.
FOLDER  README files and other texts that replace those of STUDY, with the same paths
REGEX   only OME-Zarr whose path matches, and nothing else, for a trial

The shard of a level is as large as the level, rounded up to whole chunks (512 pixels). The index is at the start: 16 bytes for each chunk, and a checksum.
The chunks keep their order: shard after shard along a Z curve, so that neighbors in the image are near each other in the file. The largest file must stay
below 5 GB, the limit of S3 for one upload. Region maps have one shard per level already.
"""
import argparse, hashlib, json, os, re, struct, sys, time
from concurrent.futures import ProcessPoolExecutor
import google_crc32c, numpy as np
MISSING = 2**64 - 1; LIMIT = 5 * 10**9


def layout(folder):
    """(metadata, shard size in pixels, chunks of a shard, shards of the level), with the settings that this script knows"""
    m = json.load(open(folder + '/zarr.json')); s, = m['codecs']; c = s['configuration']; big, small = m['chunk_grid']['configuration']['chunk_shape'], c['chunk_shape']
    assert s['name'] == 'sharding_indexed' and c['index_location'] == 'start' and [q['name'] for q in c['index_codecs']] == ['bytes', 'crc32c'] and big[0] == small[0] == m['shape'][0] and m['chunk_key_encoding'] == dict(name='default', configuration=dict(separator='/')), folder
    return m, small[1:], [b // s for b, s in zip(big[1:], small[1:])], [-(-n // b) for n, b in zip(m['shape'][1:], big[1:])]


def index(f, grid):
    """offset and length of each chunk of an open shard"""
    n = grid[0] * grid[1] * 16; b = f.read(n + 4); assert struct.unpack('<I', b[n:])[0] == google_crc32c.value(b[:n]), 'checksum of the index'
    return np.frombuffer(b[:n], '<u8').reshape(*grid, 2)


def curve(y, x): return sum((y >> b & 1) << 2 * b + 1 | (x >> b & 1) << 2 * b for b in range(20))


def shards(folder, many): return sorted(((y, x) for y in range(many[0]) for x in range(many[1]) if os.path.exists(f'{folder}/c/0/{y}/{x}')), key=lambda p: curve(*p))


def pack(a):
    old, new = a; m, chunk, grid, many = layout(old); full = [-(-n // c) for n, c in zip(m['shape'][1:], chunk)]; ix = np.full((*full, 2), MISSING, '<u8'); at = full[0] * full[1] * 16 + 4; os.makedirs(new, exist_ok=True); files = shards(old, many)
    if files:
        p = new + '/c/0/0/0'; os.makedirs(os.path.dirname(p)); start = at
        with open(p + '.part', 'wb') as out:
            out.seek(at)
            for sy, sx in files:
                with open(f'{old}/c/0/{sy}/{sx}', 'rb') as f:
                    here = index(f, grid)
                    for o, n, i, j in sorted((int(here[i, j, 0]), int(here[i, j, 1]), i, j) for i in range(grid[0]) for j in range(grid[1]) if here[i, j, 0] != MISSING):
                        f.seek(o); b = f.read(n); assert len(b) == n; ix[sy * grid[0] + i, sx * grid[1] + j] = at, n; out.write(b); at += n
            assert at > start and at < LIMIT; out.seek(0); h = ix.tobytes(); out.write(h + struct.pack('<I', google_crc32c.value(h)))
        os.replace(p + '.part', p)
    m['chunk_grid']['configuration']['chunk_shape'] = [m['shape'][0], *(f * c for f, c in zip(full, chunk))]
    with open(new + '/zarr.json', 'w') as f: json.dump(m, f, indent=1)
    return len(files), at if files else 0


def chunks(folder):
    """{(row, column) in the level: SHA-256 of the compressed bytes}, and the bytes of the files that no chunk uses"""
    m, _, grid, many = layout(folder); H = {}; spare = 0; seen = {os.path.join(d, f) for d, _, ff in os.walk(folder) for f in ff} - {folder + '/zarr.json'}
    for sy, sx in shards(folder, many):
        p = f'{folder}/c/0/{sy}/{sx}'; seen.remove(p); spare += os.path.getsize(p) - grid[0] * grid[1] * 16 - 4
        with open(p, 'rb') as f:
            here = index(f, grid)
            for i, j in np.argwhere(here[..., 0] != MISSING): o, n = map(int, here[i, j]); f.seek(o); b = f.read(n); assert len(b) == n; H[int(sy * grid[0] + i), int(sx * grid[1] + j)] = hashlib.sha256(b).digest(); spare -= n
    assert not seen, seen; return m, H, spare


def same(a):
    old, new = a; (m, H, s), (n, K, t) = chunks(old), chunks(new); wrong = [k for k in H.keys() | K.keys() if H.get(k) != K.get(k)]; q = n['chunk_grid']['configuration'].pop('chunk_shape'); m['chunk_grid']['configuration'].pop('chunk_shape')
    ok = not wrong and not s and not t and m == n and q == [m['shape'][0], *(-(-v // 512) * 512 for v in m['shape'][1:])] and os.listdir(new) in (['zarr.json'], ['zarr.json', 'c'], ['c', 'zarr.json']) and sum(len(f) for _, _, f in os.walk(new)) == 1 + bool(K)
    return ok, len(H), (q[1] // 512) * (q[2] // 512) - len(H), new


if __name__ == '__main__':
    A = argparse.ArgumentParser(); A.add_argument('study'); A.add_argument('out'); A.add_argument('--only'); A.add_argument('--text'); A.add_argument('--check', action='store_true'); a = A.parse_args(); S, O = os.path.abspath(a.study), os.path.abspath(a.out); L, rest = [], []; t = time.time()
    for d, dirs, files in os.walk(S):
        r = os.path.relpath(d, S); z = r[:r.index('.ome.zarr') + 9] if '.ome.zarr' in r else None
        if a.only and z and not re.search(a.only, z): dirs[:] = []; continue
        if z and z.startswith('rawbids/') and os.path.dirname(r) == z: L.append(r); dirs[:] = []
        else: rest += [os.path.normpath(os.path.join(r, f)) for f in files if (z or not a.only) and (r, f) != ('.', 'dandiset.yaml')]
    texts = {os.path.relpath(os.path.join(d, f), a.text) for d, _, ff in os.walk(a.text) for f in ff} if a.text else set(); assert texts <= set(rest) and not [p for p in texts if '.ome.zarr/' in p], 'texts'; rest = [p for p in rest if p not in texts]
    L.sort(key=lambda r: -sum(os.path.getsize(os.path.join(d, f)) for d, _, ff in os.walk(f'{S}/{r}') for f in ff)); jobs = [(f'{S}/{r}', f'{O}/{r}') for r in L]; cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', 4))
    if not a.check:
        if os.path.exists(O): sys.exit(f'{a.out} exists. Remove it first.')
        for p in rest: os.makedirs(os.path.dirname(f'{O}/{p}'), exist_ok=True); os.link(f'{S}/{p}', f'{O}/{p}')
        for p in texts: os.makedirs(os.path.dirname(f'{O}/{p}'), exist_ok=True); open(f'{O}/{p}', 'w').write(open(f'{a.text}/{p}').read())
        with ProcessPoolExecutor(cpus) as ex: R = list(ex.map(pack, jobs))
        print(f'{len(L)} levels: {sum(r[0] for r in R)} files -> {sum(r[1] > 0 for r in R)}, {sum(r[1] for r in R)} bytes, largest {max(r[1] for r in R)}; {len(rest)} other files linked, {len(texts)} texts written; {time.time() - t:.0f} s')
    else:
        there = {os.path.relpath(os.path.join(d, f), O) for d, _, ff in os.walk(O) for f in ff}
        levels = set(L); level = lambda p: '/'.join(p[:p.index('.ome.zarr/') + 9].split('/') + [p[p.index('.ome.zarr/') + 10:].split('/')[0]]) if '.ome.zarr/' in p else ''; others = {p for p in there if level(p) not in levels} - {'dandiset.yaml'}; bad = others ^ (set(rest) | texts) | {p for p in texts & others if open(f'{O}/{p}').read() != open(f'{a.text}/{p}').read()} | {p for p in others & set(rest) if not os.path.samefile(f'{S}/{p}', f'{O}/{p}')}
        with ProcessPoolExecutor(cpus) as ex: R = list(ex.map(same, jobs))
        wrong = [r[3] for r in R if not r[0]]; print(f'{len(R)} levels, {sum(r[1] for r in R)} chunks with the same bytes at the same place, {sum(r[2] for r in R)} empty in both, {len(wrong)} levels with a problem {wrong[:3]}; {len(rest)} other files, {len(bad)} not the same file {sorted(bad)[:3]}; {time.time() - t:.0f} s'); sys.exit(bool(wrong or bad))
