"""Compares the study on this computer with what DANDI holds. Reads public data only.

    remote.py STUDY CHECKS      CHECKS = folder with sha256sums.txt and zarr_checksums.tsv of this build

DANDI computes size and checksum of an image in a background task after the upload; its files can be read all the time.
An item without a checksum is reported as "checksum not computed yet" if all its files are on DANDI with the right size and MD5, and nothing else is there. The end code is 0 only if every checksum is there and right.
"""
import csv, hashlib, json, os, sys, time, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

API = 'https://api.dandiarchive.org/api'; ID = '001762'
RIGHT, WAITING, WRONG = 'right', 'checksum not computed yet', 'wrong'


def get(url):
    for i in range(6):
        try: return json.load(urllib.request.urlopen(url, timeout=300))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if i == 5: raise
            time.sleep(5 * 2**i)


def digest(a):
    p, kind = a
    with open(p, 'rb') as f: return hashlib.file_digest(f, kind).hexdigest()


def listing(zarr, api=None):
    """{path in the OME-Zarr: (size, MD5)} of the files on DANDI"""
    url = f'{api or API}/zarr/{zarr}/files/?limit=1000'; F = {}
    while url: r = get(url); url = r['next']; F.update({x['Key']: (x['Size'], x['ETag'].strip('"')) for x in r['results']})
    return F


def expected(study, checks):
    """{path on DANDI: (size, checksum)}: SHA-256 for a file, the DANDI checksum for an OME-Zarr. Stops if the lists do not belong to this study."""
    E = {r['path']: (int(r['bytes']), r['dandi_zarr_checksum'], int(r['files'])) for r in csv.DictReader(open(checks + '/zarr_checksums.tsv'), delimiter='\t')}
    sha = dict(reversed(l.rstrip('\n').split('  ', 1)) for l in open(checks + '/sha256sums.txt')); n = dict.fromkeys(E, 0); size = dict.fromkeys(E, 0); seen = set()
    for d, _, F in os.walk(study):
        for f in F:
            p = os.path.relpath(os.path.join(d, f), study)
            if p == 'dandiset.yaml': continue
            seen.add(p); s = os.path.getsize(os.path.join(d, f)); z = p[:p.index('.ome.zarr/') + 9] if '.ome.zarr/' in p else None
            if z: assert z in E, z; n[z] += 1; size[z] += s
            else: E[p] = (s, sha.get(p), 1)
    if seen != set(sha): raise SystemExit(f'The checksum lists do not belong to this study: {sorted(seen ^ set(sha))[:3]}')
    bad = [z for z in n if (size[z], n[z]) != (E[z][0], E[z][2])]
    if bad: raise SystemExit(f'Other size or number of files than in the checksum list: {bad[:3]}')
    return {p: v[:2] for p, v in E.items()}


def assets(api=API):
    """{path: (size, checksum, id of the OME-Zarr or None, date of the file, ETag of a single file)}"""
    url = f'{api}/dandisets/{ID}/versions/draft/assets/?' + urllib.parse.urlencode(dict(page_size=1000, metadata='true')); A = {}
    while url:
        r = get(url); url = r['next']
        for a in r['results']: g = a['metadata'].get('digest') or {}; A[a['path']] = (a['size'], g.get('dandi:dandi-zarr-checksum') if a['zarr'] else g.get('dandi:sha2-256'), a['zarr'], a['metadata'].get('blobDateModified'), g.get('dandi:dandi-etag'))
    return A


def same_files(path, item, api=None):
    """True if DANDI holds exactly the files of this item, by size and MD5 (OME-Zarr) or size and ETag (single file)"""
    if not item[2]:
        from dandi.support.digests import get_dandietag
        return item[0] == os.path.getsize(path) and item[4] == get_dandietag(path).as_str()
    here = [os.path.relpath(os.path.join(d, f), path) for d, _, F in os.walk(path) for f in F]; far = listing(item[2], api)
    if {p: os.path.getsize(f'{path}/{p}') for p in here} != {p: v[0] for p, v in far.items()}: return False
    with ThreadPoolExecutor(int(os.environ.get('SLURM_CPUS_PER_TASK', 4))) as ex: return all(ex.map(lambda p: digest((f'{path}/{p}', 'md5')) == far[p][1], here))


def state(path, item, want, api=None):
    """RIGHT, WAITING or WRONG for one item. path = the item here, item = its line of assets(), want = its line of expected()"""
    if item[1]: return RIGHT if item[:2] == want else WRONG
    return WAITING if same_files(path, item, api) else WRONG


def compare(study, checks, api=API):
    """(RIGHT, WAITING or WRONG for the whole study, report)"""
    E, A = expected(study, checks), assets(api); miss = sorted(set(E) - set(A)); more = sorted(set(A) - set(E)); both = sorted(set(E) & set(A)); S = {p: state(f'{study}/{p}', A[p], E[p], api) for p in both}
    wait = [p for p in both if S[p] == WAITING]; wrong = [p for p in both if S[p] == WRONG]; size = [p for p in wrong if A[p][1] and A[p][0] != E[p][0]]; other = [p for p in wrong if A[p][1] and p not in size]; part = [p for p in wrong if not A[p][1]]
    t = [f'{len(both)} of {len(E)} items are on DANDI, {len(both) - len(wait) - len(wrong)} with the right size and checksum'] + [f'{len(v)} {k}: {v[:3]}' for k, v in (('missing', miss), ('not in the study', more), ('with another size', size), ('with another checksum', other), ('without a checksum, and with missing or other files', part), ('with "checksum not computed yet", all files are there and right', wait)) if v]
    return WRONG if miss or more or wrong else WAITING if wait else RIGHT, '\n'.join(t)


if __name__ == '__main__': s, text = compare(sys.argv[1], sys.argv[2]); print(text); print({RIGHT: 'Complete.', WAITING: 'Checksum not computed yet.', WRONG: 'Not complete.'}[s]); sys.exit(s != RIGHT)
