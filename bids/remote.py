"""Compares the study on this computer with what DANDI holds. Reads public data only.

    remote.py STUDY CHECKS      CHECKS = folder with sha256sums.txt and zarr_checksums.tsv of this build
"""
import csv, json, os, sys, urllib.parse, urllib.request

API = 'https://api.dandiarchive.org/api'; ID = '001762'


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
    """{path: (size, checksum, id of the OME-Zarr or None, date of the file)}"""
    url = f'{api}/dandisets/{ID}/versions/draft/assets/?' + urllib.parse.urlencode(dict(page_size=1000, metadata='true')); A = {}
    while url:
        r = json.load(urllib.request.urlopen(url, timeout=300)); url = r['next']
        for a in r['results']: g = a['metadata'].get('digest') or {}; A[a['path']] = (a['size'], g.get('dandi:dandi-zarr-checksum') if a['zarr'] else g.get('dandi:sha2-256'), a['zarr'], a['metadata'].get('blobDateModified'))
    return A


def compare(study, checks, api=API):
    """(True if everything is there and right, report)"""
    E, A = expected(study, checks), assets(api); miss = sorted(set(E) - set(A)); more = sorted(set(A) - set(E)); both = set(E) & set(A)
    size = sorted(p for p in both if A[p][0] != E[p][0]); wait = sorted(p for p in both if p not in size and not A[p][1]); wrong = sorted(p for p in both if p not in size and A[p][1] and A[p][1] != E[p][1])
    t = [f'{len(both)} of {len(E)} items are on DANDI'] + [f'{len(v)} {k}: {v[:3]}' for k, v in (('missing', miss), ('not in the study', more), ('with another size', size), ('without a checksum yet', wait), ('with another checksum', wrong)) if v]
    return not (miss or more or size or wait or wrong), '\n'.join(t)


if __name__ == '__main__': ok, text = compare(sys.argv[1], sys.argv[2]); print(text); print('Complete.' if ok else 'Not complete.'); sys.exit(not ok)
