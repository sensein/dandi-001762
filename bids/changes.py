"""Shows what an upload of STUDY would change on DANDI:001762, file by file. Reads public data only and sends nothing.

    changes.py STUDY LIST [--before OLD [--page FILE]] [--packed]
    STUDY   the study to upload
    LIST    new table of all files that differ: what, bytes, path
    OLD     the study that was uploaded before. Then every file on DANDI must be the one of OLD or of STUDY, so that nobody else's change is
            overwritten. This also holds after an upload that was stopped half way.
    --packed  the shards of the images in rawbids/ may change and old ones may be deleted (repack.py)
    FILE    dandiset_metadata_proposed.json of the last upload: the DANDI page must still say the same

Works like "dandi upload --existing refresh": inside an OME-Zarr only files that are new or have another MD5 are sent, and files that are not in STUDY are
deleted from it. A single file is sent if its checksum differs and its date is later than the date on DANDI.
The end code is 0 only if no pixel file changes and nothing is deleted (see --packed), nothing is skipped, and nobody else changed a file or the page. Needs many cores: every file is read.
"""
import argparse, collections, datetime, hashlib, json, os, sys, time, urllib.error, urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import remote
from dandi_metadata import same


def get(url):
    for i in range(6):
        try: return json.load(urllib.request.urlopen(url, timeout=120))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if i == 5: raise
            time.sleep(5 * 2**i)


def inside(a):
    """{path: MD5} of one OME-Zarr on DANDI"""
    p, z = a; url = f'{remote.API}/zarr/{z}/files/?limit=1000'; F = {}
    while url: r = get(url); url = r['next']; F.update({f"{p}/{x['Key']}": x['ETag'].strip('"') for x in r['results']})
    return F


def digest(a):
    p, kind = a
    with open(p, 'rb') as f: return hashlib.file_digest(f, kind).hexdigest()


if __name__ == '__main__':
    A = argparse.ArgumentParser(); A.add_argument('study'); A.add_argument('list'); A.add_argument('--before'); A.add_argument('--page'); A.add_argument('--packed', action='store_true'); a = A.parse_args(); S = a.study.rstrip('/'); D = remote.assets()
    with ThreadPoolExecutor(8) as ex: far = {p: v[1] for p, v in D.items() if not v[2]} | {p: m for F in ex.map(inside, [(p, v[2]) for p, v in D.items() if v[2]]) for p, m in F.items()}
    near = {os.path.relpath(os.path.join(d, f), S) for d, _, ff in os.walk(S) for f in ff} - {'dandiset.yaml'}; kind = lambda p: 'md5' if '.ome.zarr/' in p else 'sha256'
    with ProcessPoolExecutor(int(os.environ.get('SLURM_CPUS_PER_TASK', 8))) as ex:
        N = sorted(near, key=lambda p: -os.path.getsize(f'{S}/{p}')); mine = dict(zip(N, ex.map(digest, [(f'{S}/{p}', kind(p)) for p in N], chunksize=8)))
        other = [p for p in far if far[p] != mine.get(p)]; old = {}
        if a.before: Q = [p for p in other if os.path.exists(f'{a.before}/{p}')]; old = dict(zip(Q, ex.map(digest, [(f'{a.before}/{p}', kind(p)) for p in Q], chunksize=8)))
    stores = {p[:p.index('.ome.zarr/') + 9] for p in near if '.ome.zarr/' in p}; date = lambda p: datetime.datetime.fromtimestamp(os.path.getmtime(f'{S}/{p}'), datetime.timezone.utc); W = {}
    for p in near:
        if p not in far: W[p] = 'new'
        elif far[p] != mine[p]: W[p] = 'skipped: date not later than on DANDI' if kind(p) == 'sha256' and D[p][3] and datetime.datetime.fromisoformat(D[p][3].replace('Z', '+00:00')) >= date(p) else 'changed'
    for p in set(far) - near: W[p] = 'deleted' if kind(p) == 'md5' and p[:p.index('.ome.zarr/') + 9] in stores else 'only on DANDI, stays'
    with open(a.list, 'w') as f: f.write('what\tbytes\tpath\n' + ''.join(f"{W[p]}\t{os.path.getsize(f'{S}/{p}') if p in near else ''}\t{p}\n" for p in sorted(W)))
    print(f'{len(near)} files in the study, {len(far)} on DANDI, {len(set(near) & set(far)) - sum(p in near and p in far for p in W)} the same')
    for w, n in sorted(collections.Counter(W.values()).items()): q = [p for p in W if W[p] == w]; print(f"{w}: {n} files, {sum(os.path.getsize(f'{S}/{p}') for p in q if p in near)} bytes; by name: {dict(collections.Counter(os.path.basename(p) for p in q).most_common(6))}; in {len({p[:p.index('.ome.zarr/')] for p in q if '.ome.zarr/' in p})} OME-Zarr")
    pixels = [p for p in W if '.ome.zarr/' in p and os.path.basename(p) != 'zarr.json']; print(f'pixel files among them: {len(pixels)}'); may = {p for p in pixels if a.packed and p.startswith('rawbids/') and '/c/' in p}; bad = len(set(pixels) - may) + sum(w not in ('new', 'changed') and not (w == 'deleted' and p in may) for p, w in W.items())
    if a.before: strange = [p for p in other if old.get(p) != far[p]]; print(f'files on DANDI that are neither of the old nor of this study: {len(strange)}', *strange[:5]); bad += len(strange)
    if a.page:
        now, said = get(f'{remote.API}/dandisets/{remote.ID}/versions/draft/'), json.load(open(a.page)); [c.pop('email', None) for x in (now, said) for c in x['contributor']]; diff = [k for k in said if not same(said[k], now.get(k))]; print(f'fields of the page that somebody changed: {diff}'); bad += len(diff)
    print('Safe to upload.' if not bad else 'STOP: look at the lines above.'); sys.exit(bad > 0)
