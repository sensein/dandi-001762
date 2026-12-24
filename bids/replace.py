"""Replaces the shards of images that are on DANDI already, so that a reader sees a broken level for as short as possible.

    replace.py NEW OLD CHECKS [--only REGEX] [--api URL] [--go]
    NEW     study with the files that DANDI should hold; only OME-Zarr in rawbids/ are looked at
    OLD     study that was uploaded before. A file on DANDI that is neither the one of NEW nor of OLD stops the script before it changes anything
    CHECKS  folder with zarr_checksums.tsv of NEW
    --go    without it, only the plan is shown

"dandi upload" sends the files of an OME-Zarr in any order, so a level can be broken for as long as its largest file takes. Here, level by level: first the
shards with new names, then the first shard, whose name both the old and the new
zarr.json use, and right after it the zarr.json that says how to read it. S3 shows a file only
when all of it is there. Old shards that nothing uses any more are deleted at the end, when all levels are new. To go back, swap NEW and OLD.
Can be started again after a stop. Run "dandi upload" on the same files afterwards: it finds them and only writes their size and checksum into the DANDI metadata.
DANDI computes the checksum of an image in a background task, sometimes an hour later. Until then its files are compared by MD5, the line says "checksum not computed yet", and the script goes on. A checksum that is there and differs is an error.
Needs dandi 0.86.0, and with --go the environment variable DANDI_API_KEY.
"""
import argparse, base64, csv, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import remote
from changes import inside
from remote import digest


def files(folder): return {os.path.relpath(os.path.join(d, f), folder) for d, _, ff in os.walk(folder) for f in ff}


def plan(z, zarr, new, old):
    """({level: files to send, in order}, old shards to delete)"""
    far = {p[len(z) + 1:]: m for p, m in inside((z, zarr)).items()}; N, O = f'{new}/{z}', f'{old}/{z}'; here = {p: digest((f'{N}/{p}', 'md5')) for p in files(N)}; strange = [p for p in far if far[p] != here.get(p) and not (os.path.exists(f'{O}/{p}') and far[p] == digest((f'{O}/{p}', 'md5')))]
    assert not strange, f'{z}: neither the new nor the old file is on DANDI: {strange[:3]}'
    send = {}
    for p in sorted((p for p in here if far.get(p) != here[p]), key=lambda p: (p.endswith('zarr.json'), p.endswith('/c/0/0/0'), p)): assert re.fullmatch(r'\d+/(zarr\.json|c/0/\d+/\d+)', p), f'{z}: {p} is not a file of a level'; send.setdefault(p.split('/')[0], []).append((p, here[p]))
    gone = sorted(set(far) - set(here)); assert all(re.fullmatch(r'\d+/c/0/\d+/\d+', p) for p in gone), f'{z}: only shards may be deleted'
    return send, gone


ONE_DELETE = threading.Lock()      # several at a time are too much for the server


def delete(client, z, zarr, paths):
    """DANDI may delete files and still answer with an error. The client asks again and hears that a file does not exist: then only what is still there is deleted"""
    from requests import HTTPError
    for i in range(0, len(paths), 100):
        todo = paths[i:i + 100]
        for n in range(5):
            try:
                with ONE_DELETE: client.delete(f'/zarr/{zarr}/files/', json=[dict(path=p) for p in todo])
                break
            except HTTPError as e:
                if n == 4 or e.response is None or e.response.status_code != 400 or 'does not exist' not in str(e): raise
            far = {p[len(z) + 1:] for p in inside((z, zarr))}; todo = [p for p in todo if p in far]
            if not todo: break


def replace(client, storage, z, zarr, new, send, gone, want):
    from dandi.files.zarr import UploadItem, UploadStatus, _upload_zarr_file
    def put(p, md5):
        for i in range(5):
            url, = client.post(f'/zarr/{zarr}/files/', json=[dict(path=p, base64md5=base64.b64encode(bytes.fromhex(md5)).decode())]); f = Path(f'{new}/{z}/{p}')
            r = _upload_zarr_file(storage, None, url, UploadItem(p, f, md5, f.stat().st_size, 'application/json' if p.endswith('.json') else None))
            if r.status == UploadStatus.SUCCESS: return time.time()
            if r.status == UploadStatus.FAILED: raise r.error
            time.sleep(5 * 2**i)
        raise RuntimeError(f'{z}/{p} was refused')
    def level(todo):
        t = [put(*x) for x in todo[-2:]] if len(todo) < 3 else [*ex2.map(lambda x: put(*x), todo[:-2]), *(put(*x) for x in todo[-2:])]
        first = todo[0][0].split('/')[0] + '/c/0/0/0'
        if first in gone: delete(client, z, zarr, [first]); gone.remove(first); t.append(time.time())      # going back: the old zarr.json would take it for its own first shard
        return t[-1] - t[-2] if len(t) > 1 else 0
    start, count = time.time(), len(gone)
    with ThreadPoolExecutor(6) as ex, ThreadPoolExecutor(6) as ex2: gap = max(ex.map(level, send.values()), default=0)
    done = time.time()
    delete(client, z, zarr, gone)
    if send or gone or client.get(f'/zarr/{zarr}/')['status'] == 'Pending': client.post(f'/zarr/{zarr}/finalize/')
    left = plan(z, zarr, new, new); assert left == ({}, []), f'{z}: not complete: {left}'
    for i in range(120):
        r = client.get(f'/zarr/{zarr}/')
        if r['status'] == 'Complete' or r['checksum'] or r.get('ingestion_deferred_until'): break
        time.sleep(5)
    assert r['checksum'] == want or not r['checksum'] and r['status'] != 'Complete', f'{z}: other checksum on DANDI'
    return f"{z}: {sum(map(len, send.values()))} files sent in {done - start:.0f} s, {count} old shards deleted, a level was broken for at most {gap:.1f} s, DANDI: {'checksum right' if r['checksum'] else 'checksum not computed yet'}"


if __name__ == '__main__':
    A = argparse.ArgumentParser(); [A.add_argument(k) for k in ('new', 'old', 'checks')]; A.add_argument('--only', default=''); A.add_argument('--api', default=remote.API); A.add_argument('--go', action='store_true'); A.add_argument('--at-a-time', type=int, default=4); a = A.parse_args(); remote.API = a.api
    want = {r['path']: r['dandi_zarr_checksum'] for r in csv.DictReader(open(a.checks + '/zarr_checksums.tsv'), delimiter='\t')}; ids = {p: v[2] for p, v in remote.assets(a.api).items() if v[2]}; size = lambda p: sum(os.path.getsize(f'{a.new}/{p}/{f}') for f in files(f'{a.new}/{p}'))
    Z = sorted((p for p in want if p.startswith('rawbids/') and re.search(a.only, p)), key=size); assert Z and all(z in ids for z in Z), 'images that are not on DANDI'
    with ThreadPoolExecutor(int(os.environ.get('SLURM_CPUS_PER_TASK', 4))) as ex: P = dict(zip(Z, ex.map(lambda z: plan(z, ids[z], a.new, a.old), Z)))
    n = [(p, z) for z, (s, _) in P.items() for t in s.values() for p, _ in t]; print(f'{len(Z)} OME-Zarr: {len(n)} files to send, {sum(os.path.getsize(f"{a.new}/{z}/{p}") for p, z in n) / 1e9:.2f} GB, {sum(len(g) for _, g in P.values())} old shards to delete', flush=True)
    if not a.go: print('Nothing sent.'); sys.exit()
    from dandi.dandiapi import DandiAPIClient, RESTFullAPIClient
    with DandiAPIClient(a.api, token=os.environ['DANDI_API_KEY']) as client, RESTFullAPIClient('http://nil.nil') as storage, ThreadPoolExecutor(a.at_a_time) as ex:
        for text in ex.map(lambda z: replace(client, storage, z, ids[z], a.new, *P[z], want[z]), Z): print(time.strftime('%T'), text, flush=True)
    print('Done.')
